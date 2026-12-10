"""Learn bounded per-tile gains on frozen, same-dataset directional proposals."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import adaptive_iq_frontend_study as bench
from . import directional_iq_recovery as net
from . import directional_iq_study as study
from . import evidence_conditioned_study as fit

READOUTS=('raw','previous_peer','previous_innovation','protected_half','adaptive_gain',
          'selective_gain','selective_shape','evidence_agreement')


def pool(value,width):
    return value.reshape(*value.shape[:-1],-1,width).mean(-1)


def expand(value,width):
    return value.repeat_interleave(width,dim=-1)


def features(args,protected,innovation):
    y,d,_,state,peer,trust=args
    w,log_error=protected(*args)
    left=y-w
    right=y-innovation(*args)[0]
    width=32 if y.shape[-1]<=512 else 128
    floor=state[:,:1].clamp_min(1e-9)
    norms=[pool(a.abs().square(),width).clamp_min(1e-9) for a in (left,right,y,d,peer)]
    a,b,c,fr,pe=norms
    cr=pool(left*right.conj(),width)/(a*b).sqrt()
    peer_alignment=pool(left*peer.conj(),width)/(a*pe).sqrt()
    planes=[((item/floor).log().clamp(-15.,15.)/8) for item in (a,b,c,fr,pe)]
    planes.extend((cr.real,cr.imag,peer_alignment.real,peer_alignment.imag,pool(trust,width),
                   (log_error/10).expand_as(c)))
    return torch.stack(planes,1),left,right,log_error,cr.real


class Dose(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(11,width,5,padding=2),nn.SiLU(),
                                nn.Conv1d(width,width,5,padding=4,dilation=2),nn.SiLU(),
                                nn.Conv1d(width,width,3,padding=1),nn.SiLU())
        self.out=nn.Conv1d(width,4,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,planes,left,right):
        width=left.shape[-1]//planes.shape[-1]
        h=self.out(self.body(planes))
        trade=h[:,:2].softmax(1)
        scale=.70*h[:,2].sigmoid()
        edit=expand(scale*trade[:,0],width)*left+expand(scale*trade[:,1],width)*right
        return edit,h[:,3]


def paired_loss(model,x,source,valid,rows,idx):
    planes,left,right=(t[idx] for t in x)
    edit,utility=model(planes,left,right)
    ii=rows[idx]
    y=source['y'][ii]
    noise=y-source['z'][ii]
    width=y.shape[-1]//planes.shape[-1]
    mask=valid[ii]
    missing,orth=net.component_errors(edit,noise,mask,width)
    n,e=noise*mask,edit.detach()*mask
    floor=(source['state'][ii,:1]+.015*net.energy(y,mask)).clamp_min(1e-8)
    local_gain=(2*pool((e*n.conj()).real,width)-pool(e.abs().square(),width))/floor
    score=F.smooth_l1_loss(utility,local_gain.clamp(-2.,2.),beta=.25)
    return missing.mean()+3.*orth.mean()+1.25*net.structure(y-edit,source['z'][ii],mask,width)+.15*score


@torch.no_grad()
def cache(dataset,rows,protected,innovation,batch):
    features_only=[]
    for idx in rows.split(batch):
        features_only.append(features(study.inputs(dataset,idx),protected,innovation)[:3])
    return tuple(torch.cat(group) for group in zip(*features_only,strict=True))


def train(side,source,output,parent,prior,steps,batch,width,seed,device):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    protected=study.load(parent/'protected'/'model.pt',side,'protected',device)
    innovation=fit.load_net(prior,side,device,expected='innovation')
    l,data,lmask,lr=study.prep_rows(source,'fit',side,device)
    r,validation,rmask,rr=study.prep_rows(source,'val',side,device)
    if np.intersect1d(l['index'],r['index']).size:
        raise ValueError('Dose fitting and calibration must be physically disjoint')
    a,b=(cache(d,j,protected,innovation,batch) for d,j in ((data,lr),(validation,rr)))
    lt,rt=(torch.arange(len(j),device=device) for j in (lr,rr))
    def train_loss(m,index):
        return paired_loss(m,a,data,lmask,lr,index)
    def check_loss(m,index):
        return paired_loss(m,b,validation,rmask,rr,index)
    dose=study.optimize(side,'confidence_dose',Dose(width).to(device),output,steps,batch,width,seed,lt,rt,train_loss,check_loss)
    with torch.no_grad():
        criterion=torch.cat([dose(*(t[idx] for t in b))[1] for idx in rt.split(batch)])
    threshold=float(torch.quantile(criterion,.45))
    bench.write_json(output/'dose.json',dict(side=side,minimum_utility=max(0.,threshold),
                                           val_tiles=criterion.numel(),scale_max=.70,shape_dose=.125))
    print('DOSE_SOURCE_TRAINING_COMPLETE',side,flush=True)


class FrozenDose:
    def __init__(self,side,root,parent,peer,innovation,device):
        import json
        self.peer=fit.load_net(peer,side,device,expected='peer')
        self.innovation=fit.load_net(innovation,side,device,expected='innovation')
        self.protected=study.load(parent/'protected'/'model.pt',side,'protected',device)
        self.shape=study.load(parent/'local_shape'/'model.pt',side,'local_shape',device)
        self.parent=study.read_config(parent)
        archive=torch.load(root/'confidence_dose'/'model.pt',weights_only=True,map_location=device)
        cfg=archive['config']
        saved=json.loads((root/'dose.json').read_text(encoding='utf-8'))
        if cfg['side']!=side or cfg['mode']!='confidence_dose' or self.parent['side']!=side or saved['side']!=side:
            raise ValueError('Confidence checkpoints must match the data side')
        self.model=Dose(cfg['width']).to(device).eval()
        self.model.load_state_dict(archive['state'],strict=True)
        self.utility=saved['minimum_utility']

    @torch.no_grad()
    def __call__(self,args,sp,st,valid):
        y,d,taps,state,peer,trust=args
        first=self.peer(y,d,taps,state,sp,st)[0]
        planes,left,right,log_error,consistency=features(args,self.protected,self.innovation)
        edit,confidence=self.model(planes,left,right)
        width=y.shape[-1]//planes.shape[-1]
        router=expand((confidence>self.utility)&(consistency>.15),width)
        enabled=(state[:,3:4]>0)&(state[:,:1]/net.energy(y,valid).clamp_min(1e-8)>self.parent['raw_disturbance_floor'])
        def emit(delta):
            return torch.where(enabled&valid,y+delta,y)
        selection=-edit*router
        agreement=.5*expand(((consistency-.35)/.65).clamp(0.,1.),width)
        low=enabled&(log_error<=self.parent['shape_quality_log_ceiling'])&router.any(-1,keepdim=True)
        wave=torch.where(enabled&valid,y-left,y)
        shape=.125*self.shape(wave,y,taps,peer,trust,log_error)
        return (y,first,y-right,emit(-.5*left),emit(-edit),emit(selection),
                emit(selection+shape*router*low),emit(-agreement*left)),low


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('side',choices=('wisig','lora'))
    for path in ('source','output','parent','prior'):
        p.add_argument(path,type=Path)
    p.add_argument('--steps',type=int,default=1600)
    p.add_argument('--batch',type=int,default=28)
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--seed',type=int,default=2026121047)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    train(a.side,a.source,a.output,a.parent,a.prior,a.steps,a.batch,a.width,a.seed,a.device)


if __name__=='__main__':
    main()
