"""Held source only. Compare oracle tangent coverage with the actual single-packet step."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

from band_space import ARMS,describe,spectral,norm,dot,tangent,waveform,shared_plane
from band_space_data import alignment
from bindings import VIEWS
from export_long import held
from export_unified_g import native_model,policy
from iq_inverse import power,delay
from probe_unified_g import source_reader


def spans(desc,truth,basis):
    z=spectral(desc[:,0]).cdouble()
    u=z/norm(z)
    target=spectral(truth).cdouble()
    rhs=tangent(target/norm(target),u)
    common=shared_plane(rhs,u,basis.cdouble())
    def cols(v):
        w=spectral(v).cdouble()
        return w/norm(w).clamp_min(.0001)
    waves=desc[:,1:]
    v=cols(waves)
    directions=torch.cat((v,1j*v,cols(delay(waves,-1)),cols(delay(waves,1))),1)
    separate=tangent(directions,u[:,None])
    def solve(terms,t):
        # 16 complex bins are 32 real coordinates.
        a=torch.view_as_real(terms).flatten(-2).movedim(1,-1)
        b=torch.view_as_real(t).flatten(-2).unsqueeze(-1)
        a=F.normalize(a,dim=-2,eps=1.e-8)
        coeff=torch.linalg.solve(a.mT@a+1.e-4*torch.eye(16,dtype=a.dtype),a.mT@b)
        return torch.view_as_complex((a@coeff).squeeze(-1).reshape(*t.shape,2).contiguous())
    distinct=separate-shared_plane(separate,u[:,None],basis.cdouble())
    steps=(common,solve(separate,rhs),common+solve(distinct,rhs-common))
    def restore(d):
        v=u*(1-power(d).sum(-1,True)).clamp_min(0.).sqrt()+d
        return waveform(v/norm(v)*norm(z)).cfloat()
    return torch.stack([restore(q) for q in steps],1)


@torch.inference_mode()
def run(side,baseline,models,refs,readers,stats,out):
    y,trace=held(baseline,side)
    score=source_reader(side,readers,stats)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Wrong source")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    base=native_model(side,"BS0",models)
    batch=12
    desc,c=[torch.cat(p) for p in zip(*(describe(v,base.prior) for v in y.split(batch)),strict=True)]
    prior=desc[:,0]
    target=alignment(side,prior,x)
    teacher=score(x)
    label=teacher.argmax(1)
    first=score(prior).argmax(1)==label
    a=spectral(prior)
    t=spectral(target)
    u=a/norm(a)
    rhs=tangent(t/norm(t),u)
    groups=torch.cat([spans(v,w,base.basis) for v,w in zip(desc.split(batch),target.split(batch),strict=True)])
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","key","scene","n","agree","fix","harm","kl","error",
                    "tangent_removed","fraction_better","cos","cell_energy_drift"])
        def measure(key,z):
            actual=spectral(z)
            drift=(norm(actual)-norm(a)).abs()
            torch.testing.assert_close(norm(actual),norm(a),rtol=5.e-5,atol=1.e-5)
            step=torch.zeros_like(rhs) if key=="PM0" else tangent(actual/norm(actual),u)
            before=power(rhs).sum((1,2,3))
            after=power(rhs-step).sum((1,2,3))
            cos=dot(step,rhs).sum((1,2,3))/(power(step).sum((1,2,3))*before).clamp_min(1.e-10).sqrt()
            logits=score(z)
            hit=logits.argmax(1)==label
            kl=F.kl_div(logits.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
            for j,scene in enumerate((*VIEWS[1:],"six")):
                i=slice(j*50,j*50+50) if j<6 else slice(None)
                w.writerow([side,key,scene,len(hit[i]),int(hit[i].sum()),int((hit&~first)[i].sum()),
                            int((~hit&first)[i].sum()),float(kl[i].mean()),float(power(z[i]-target[i]).mean()),
                            float(1.-after[i].sum()/before[i].sum()),float((after[i]<before[i]).float().mean()),
                            float(cos[i].mean()),float(drift[i].max())])
            print(side,key,int(hit.sum()),flush=True)
            f.flush()
        measure("PM0",prior)
        for name,v in zip(("ref_shared","ref_single","ref_joint"),groups.unbind(1),strict=True):
            measure(name,v)
        for key in ARMS:
            model=native_model(side,key,models)
            torch.testing.assert_close(model.basis,base.basis,atol=3.e-5,rtol=1.e-4)
            z=torch.cat([model.solver(p,q,model.basis)
                         for p,q in zip(desc.split(batch),c.split(batch),strict=True)])
            torch.testing.assert_close(z[:2],model(y[:2]),atol=2.e-5,rtol=1.e-4)
            measure(key,z)


if __name__=="__main__":
    policy()
    run(sys.argv[1],*map(Path,sys.argv[2:]))
