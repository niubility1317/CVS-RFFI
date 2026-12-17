"""Clean-reference projection diagnostic on held source. No deployable oracle coefficients."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from bindings import VIEWS
from coherent_consensus import phase_tie
from export_long import held
from export_unified_g import native_model,policy
from iq_inverse import power,delay
from probe_unified_g import source_reader


def cells(v):
    f=torch.fft.fft(v.cdouble().reshape(*v.shape[:-1],-1,256),norm="ortho")
    return torch.view_as_real(f.reshape(*v.shape[:-1],-1,16)).flatten(-2)


def iq(v):
    z=torch.view_as_complex(v.reshape(len(v),-1,256,2).contiguous())
    return torch.fft.ifft(z,norm="ortho").flatten(1).cfloat()


def projected_direction(prior,target,choices):
    z,t=cells(prior),cells(target)
    radius=z.norm(dim=-1,keepdim=True)
    u=z/radius.clamp_min(1.e-10)
    v=t/t.norm(dim=-1,keepdim=True).clamp_min(1.e-10)
    def tangent(x):
        return x-u*((u*x).sum(-1,True))
    columns=torch.stack([F.normalize(tangent(cells(c)),dim=-1,eps=1.e-8) for c in choices],-1)
    rhs=tangent(v)
    gram=columns.mT@columns+1.e-4*torch.eye(len(choices),device=z.device)
    coef=torch.linalg.solve(gram,columns.mT@rhs[...,None])
    step=(columns@coef).squeeze(-1)
    total=rhs.square().sum()
    leftover=(rhs-step).square().sum()
    # Retract in the hemisphere around the initial direction and keep cell energy.
    h=u*(1-step.square().sum(-1,True)).clamp_min(0.).sqrt()+step
    out=F.normalize(h,dim=-1)*radius
    torch.testing.assert_close(out.norm(dim=-1),radius.squeeze(-1),atol=2.e-8,rtol=2.e-6)
    return iq(out),float(leftover),float(total)


@torch.inference_mode()
def run(side,baseline,models,refs,readers,stats,out,controls=False):
    y,trace=held(baseline,side)
    score=source_reader(side,readers,stats)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Wrong source")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    m=native_model(side,"PM0",models).cuda()
    data=[m.represent(v.cuda(),details=True)[:4] for v in y.split(12)]
    a,terms,weights,logits=[torch.cat(p).cpu() for p in zip(*data,strict=True)]
    prior=m.apply_coef(a,terms,weights@m.coef.cpu())
    target=x if side=="wisig" else phase_tie(prior,x,torch.zeros(len(x),1))[0]
    teacher=score(x)
    label=teacher.argmax(1)
    first=score(prior).argmax(1)==label
    shift=logits.softmax(1)[:,2:3]
    raw=y+shift*(delay(y,-24)-y)
    raw=phase_tie(prior,raw,shift)[0]-prior
    terms=list(terms.unbind(1))
    expanded=terms+[1j*v for v in terms]
    measured=expanded+[raw,1j*raw]
    neighbors=measured+[delay(v,d) for v in (raw,*terms) for d in (-1,1)]
    bases=[("single",[prior-a]),("three",terms),("complex",expanded),
           ("measurement",measured),("neighbors",neighbors)]
    if controls:
        # Keep the same scene and feature construction but use a different source packet.
        perm=torch.arange(len(y)).reshape(6,50).roll(1,1).flatten()
        gen=torch.Generator().manual_seed(2026121813)
        random=[torch.randn(prior.shape,dtype=prior.dtype,generator=gen) for _ in range(16)]
        bases=[("random16",random),("different_packet16",[v[perm] for v in neighbors])]
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","span","d","alignment_energy_recovered","scene","n","agree","fix","harm","kl","error"])
        for name,basis in bases:
            parts=[projected_direction(prior[i:i+20],target[i:i+20],[u[i:i+20] for u in basis])
                   for i in range(0,len(y),20)]
            z=torch.cat([p[0] for p in parts])
            recovered=1.-sum(p[1] for p in parts)/max(sum(p[2] for p in parts),1.e-10)
            logits=score(z)
            hit=logits.argmax(1)==label
            kl=F.kl_div(logits.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
            for j,scene in enumerate((*VIEWS[1:],"six")):
                u=slice(j*50,j*50+50) if j<6 else slice(None)
                w.writerow([side,name,len(basis),recovered if j==6 else "",scene,len(hit[u]),int(hit[u].sum()),
                            int((hit&~first)[u].sum()),int((~hit&first)[u].sum()),float(kl[u].mean()),
                            float(power(z[u]-target[u]).mean())])
            print(side,name,int(hit.sum()),recovered,flush=True)
            f.flush()


if __name__=="__main__":
    policy()
    run(sys.argv[1],*map(Path,sys.argv[2:8]),controls=sys.argv[8:]==["--controls"])
