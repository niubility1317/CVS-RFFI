"""Post-hoc source-only CPAR geometry and gallery sensitivity. No optimization."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.osr.rffi_models import CPAR,augment,distance,prototypes
from experiments.osr.cpar_repair import Student


@torch.no_grad()
def run(source,weights,validation,arm):
    torch.set_num_threads(4)
    torch.manual_seed(2026092701)
    x=torch.from_numpy(np.load(source/'L_s_x.npy',allow_pickle=False))
    y=torch.from_numpy(np.load(source/'L_s_metadata.npz',allow_pickle=False)['y']).long()
    assert torch.bincount(y).tolist()==[1050]*6
    idx=torch.cat([torch.where(y==i)[0] for i in range(6)])
    x=x[idx]
    samples=x.view(6,1050,2,256)[:,:48].reshape(-1,2,256)
    eq=torch.arange(6).repeat_interleave(48)
    same=eq[:,None]==eq
    model=(CPAR() if arm=='old' else Student(arm,-.35)).eval()
    def trace():
        h=samples
        rows=[]
        for i,layer in enumerate(model.body):
            h=layer(h)
            if i not in (6,7,8):
                continue
            r,j=h.chunk(2,1)
            z=F.normalize((r*r+j*j+1e-12).sqrt().flatten(1))
            sim=z@z.T
            rows.append(dict(layer=i,scatter=z.var(0).sum().item(),
                same=sim[same&~torch.eye(len(z),dtype=torch.bool)].mean().item(),
                other=sim[~same].mean().item()))
        return rows
    start=trace()
    ck=torch.load(weights,map_location='cpu',weights_only=True)
    model.load_state_dict(ck[0] if arm=='old' else ck)
    end=trace()
    with np.load(validation,allow_pickle=False) as f:
        val=torch.from_numpy(f['z'])
    target=torch.arange(6).repeat_interleave(300).repeat(15)
    assert len(val)==len(target)
    rows=[]
    for name in ('clean','high_snr','paper'):
        torch.manual_seed(2026092702)
        v=1 if name=='clean' else 8
        z=torch.cat([model(b if v==1 else augment(b,v,False,name)) for b in x.split(32)])
        bank,scale=prototypes(z.reshape(6,1050,v,-1),2)
        for use_scale in (False,True):
            pred=distance(val,bank,scale if use_scale else 1.).argmin(1)
            rows.append(dict(profile=name,views=v,scaled=use_scale,
                             accuracy=(pred==target).float().mean().item(),
                             counts=torch.bincount(pred,minlength=6).tolist(),
                             cosine=float((bank@bank.T)[~torch.eye(6,dtype=torch.bool)].mean()),
                             scales=scale.tolist()))
    # Change one input transformation at a time, with the same L subset for all.
    torch.manual_seed(2026092702)
    sub=x.view(6,1050,2,256)[:,torch.randperm(1050)[:150]].reshape(-1,2,256)
    b=sub.repeat_interleave(8,0)
    t=torch.rand(4,len(b),1)
    phase=t[0]*2*torch.pi
    a,j=b.unbind(1)
    rotated=torch.stack([a*phase.cos()-j*phase.sin(),a*phase.sin()+j*phase.cos()],1)
    gain=(.92+.16*t[1])[:,None]
    shift=(torch.arange(256)-(t[2]*9).long()+4)%256
    noise=torch.randn_like(b)*b.square().mean((1,2),keepdim=True).sqrt()
    def shifted(z):
        return z.gather(2,shift[:,None].expand(-1,2,-1))
    interventions={'clean':b,'phase':rotated,'gain':gain*b,'shift':shifted(b),
                   'noise_paper':b+noise*10**(-(4+6*t[3][:,None])/20),
                   'noise_high_snr':b+noise*10**(-(24+12*t[3][:,None])/20),
                   'phase_gain_shift':shifted(rotated)*gain}
    effects=[]
    for name,batch in interventions.items():
        z=torch.cat([model(u) for u in batch.split(256)])
        bank,scale=prototypes(z.reshape(6,150,8,-1),2)
        acc=[]
        for weight in (1.,scale):
            pred=distance(val,bank,weight).argmin(1)
            acc.append((pred==target).float().mean().item())
        effects.append(dict(perturbation=name,cosine=acc[0],scaled=acc[1]))
    return dict(arm=arm,start=start,trained=end,gallery=rows,isolated=effects)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('weights',type=Path)
    parser.add_argument('validation',type=Path)
    parser.add_argument('arm')
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    report=run(a.source,a.weights,a.validation,a.arm)
    a.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(report['trained'])
    print([(r['profile'],r['scaled'],round(r['accuracy'],5)) for r in report['gallery']])
