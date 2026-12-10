"""Fit directional restore stages independently on each dataset's legal paired source."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import evidence_conditioned_study as fit
from . import adaptive_iq_frontend_study as bench
from . import directional_iq_recovery as net

MODES = (*net.DENOISE_MODES, 'local_shape')
READOUTS = ('raw','previous_peer','previous_innovation','direction','protected',
            'protected_half','shape_low_residual','shape_all')


def read_config(folder):
    return json.loads((folder/'decision.json').read_text(encoding='utf-8'))


def load(path,side,mode,device):
    data=torch.load(path,weights_only=True,map_location=device)
    config=data['config']
    if (side,mode)!=(config['side'],config['mode']):
        raise ValueError('Checkpoint must match its registered dataset and stage')
    model=(net.LocalShape(config['width']) if mode=='local_shape' else net.Directional(mode,config['width'])).to(device)
    model.load_state_dict(data['state'],strict=True)
    return model.eval()


def optimize(side,mode,model,folder,steps,batch,width,seed,train_indices,check_indices,train_loss,check_loss):
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.004)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00012)
    config=dict(side=side,mode=mode,width=width,steps=steps,batch=batch,seed=seed,
                fit_rows=len(train_indices),validation_rows=len(check_indices),
                parameters=sum(x.numel() for x in model.parameters()))
    run=folder/mode
    run.mkdir()
    bench.write_json(run/'config.json',config)
    if len(train_indices)<8 or len(check_indices)<8:
        raise ValueError('Need at least eight paired training and validation rows')
    best,step_at,snapshot=float('inf'),None,None
    for step in range(1,steps+1):
        idx=train_indices[torch.randint(len(train_indices),(batch,),device=train_indices.device)]
        opt.zero_grad(set_to_none=True)
        loss=train_loss(model,idx)
        if not bool(loss.isfinite()):
            raise FloatingPointError(mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
        opt.step()
        sched.step()
        if step==1 or step%120==0 or step==steps:
            model.eval()
            with torch.no_grad():
                val=sum(float(check_loss(model,part))*len(part) for part in check_indices.split(batch))/len(check_indices)
            if val<best:
                best,step_at,snapshot=val,step,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print('FIT',side,mode,step,steps,float(loss),val,flush=True)
            model.train()
    with (run/'model.pt').open('xb') as output:
        torch.save(dict(config=config,step=step_at,value=best,state=snapshot),output)
    model.load_state_dict(snapshot,strict=True)
    print('FROZEN',side,mode,step_at,best,flush=True)
    return model.eval()


def inputs(source,idx):
    return tuple(source[k][idx] for k in fit.INPUTS)


def prep_rows(root,stage,side,device):
    metadata,data=fit.gpu_rows(root,stage,device)
    if str(metadata['side'])!=side or metadata['peer_kind']!='consensus':
        raise ValueError('Only registered same-side paired consensus data may be used')
    scene=torch.tensor(metadata['scene'].tolist(),device=device)
    valid=net.coordinates(side,scene,data['y'])
    practical=torch.nonzero(scene!=0).flatten()
    return metadata,data,valid,practical


@torch.no_grad()
def cache_shape(parent,data,valid,indices,batch):
    retained=[]
    for ix in indices.split(batch):
        y,d,h,s,p,q=inputs(data,ix)
        estimate,confidence=parent(y,d,h,s,p,q)
        estimate=torch.where(valid[ix],estimate,y)
        ideal=net.gauge(data['x'][ix],data['z'][ix],valid[ix])
        retained.append((estimate,confidence,ideal))
    return tuple(torch.cat(parts) for parts in zip(*retained,strict=True))


def train(side,root,folder,steps,shape_steps,batch,width,seed,device):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    l,source,lmask,lscene=prep_rows(root,'fit',side,device)
    r,valid,rmask,rscene=prep_rows(root,'val',side,device)
    if np.intersect1d(l['index'],r['index']).size:
        raise ValueError('Source fitting and calibration physical packets overlap')
    def make_loss(data,mask):
        def paired(model,ix):
            return net.direction_objective(model,inputs(data,ix),data['z'][ix],mask[ix])
        return paired
    for mode in net.DENOISE_MODES:
        torch.manual_seed(seed)
        parent=optimize(side,mode,net.Directional(mode,width).to(device),folder,steps,batch,width,seed,lscene,rscene,
                        make_loss(source,lmask),make_loss(valid,rmask))
    ca=cache_shape(parent,source,lmask,lscene,batch)
    cb=cache_shape(parent,valid,rmask,rscene,batch)
    predicted=cb[1].flatten()
    threshold=float(torch.quantile(predicted,.40))
    severity=(valid['state'][:,:1]/net.energy(valid['y'],rmask).clamp_min(1e-8)).flatten()
    clean=torch.tensor(r['scene'].tolist(),device=device)==0
    high_clean=float(severity[clean].max())
    low_practical=float(torch.quantile(severity[~clean],.05))
    floor=(high_clean*low_practical)**.5 if high_clean<low_practical else high_clean
    low_val=predicted<=threshold
    ratio=(net.energy(cb[0]-valid['z'][rscene],rmask[rscene])
           /net.energy(valid['y'][rscene],rmask[rscene]).clamp_min(1e-8)).flatten()
    decision=dict(side=side,shape_quality_log_ceiling=threshold,raw_disturbance_floor=floor,
                  clean_ceiling=high_clean,fit_packets=int(np.unique(l['index']).size),
                  validation_packets=int(np.unique(r['index']).size),low_ratio_median=float(ratio[low_val].median()),
                  high_ratio_median=float(ratio[~low_val].median()),quality_calibration_rows=len(low_val))
    bench.write_json(folder/'decision.json',decision)
    ranges=(torch.nonzero(ca[1].flatten()<=threshold).flatten(),torch.nonzero(low_val).flatten())
    def shape_loss(data,mask,indices,cache):
        def paired(model,idx):
            ii=indices[idx]
            y,_,taps,_,peer,trust=inputs(data,ii)
            w,q,ideal=(v[idx] for v in cache)
            edit=model(w,y,taps,peer,trust,q)
            normalizer=(net.energy(ideal,mask[ii])+.02*net.energy(y,mask[ii])).clamp_min(1e-8)
            error=net.energy(edit-ideal,mask[ii])/normalizer
            return error.mean()+.2*F.smooth_l1_loss(edit.abs().mean(-1),ideal.abs().mean(-1))
        return paired
    torch.manual_seed(seed+1)
    optimize(side,'local_shape',net.LocalShape(width).to(device),folder,shape_steps,batch,width,seed+1,
             *ranges,shape_loss(source,lmask,lscene,ca),shape_loss(valid,rmask,rscene,cb))
    print('DIRECTIONAL_SOURCE_TRAINING_COMPLETE',side,flush=True)


class Frozen:
    def __init__(self, side, folder, peer, innovation, device):
        self.side=side
        self.prior_peer=fit.load_net(peer,side,device,expected='peer')
        self.prior_innovation=fit.load_net(innovation,side,device,expected='innovation')
        self.direction,self.protected,self.shape=(load(folder/m/'model.pt',side,m,device) for m in MODES)
        self.decision=read_config(folder)
        if self.decision['side']!=side or not all(np.isfinite(self.decision[k]) for k in
                ('shape_quality_log_ceiling','raw_disturbance_floor')):
            raise ValueError('Gates require a finite same-side calibration')

    @torch.no_grad()
    def __call__(self,args,sp,st,valid):
        y,d,h,s,p,q=args
        old=self.prior_peer(y,d,h,s,sp,st)[0]
        base=self.prior_innovation(*args)[0]
        a,_=self.direction(*args)
        b,quality=self.protected(*args)
        floor=self.decision['raw_disturbance_floor']
        enabled=(s[:,3:4]>0)&(s[:,0:1]/net.energy(y,valid).clamp_min(1e-8)>floor)
        denoise=lambda wave: torch.where(enabled & valid,wave,y)
        a,b=denoise(a),denoise(b)
        shape=denoise(b+self.shape(b,y,h,p,q,quality))
        low=enabled & (quality<=self.decision['shape_quality_log_ceiling'])
        return (y,old,base,a,b,.5*(y+b),torch.where(low,shape,b),shape),low


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('side',choices=('wisig','lora'))
    p.add_argument('root',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--steps',type=int,default=1800)
    p.add_argument('--shape-steps',type=int,default=1000)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--width',type=int,default=96)
    p.add_argument('--seed',type=int,default=2026121031)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    train(a.side,a.root,a.folder,a.steps,a.shape_steps,a.batch,a.width,a.seed,a.device)


if __name__=='__main__':
    main()
