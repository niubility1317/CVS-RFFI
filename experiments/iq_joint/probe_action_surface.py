"""Measure the attainable versus learned action costs on held source packets."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

from action_surface import ARMS,chart,grid,move
from band_space import waveform
from band_space_data import alignment
from bindings import VIEWS
from export_long import held
from export_unified_g import native_model,policy
from iq_inverse import power
from probe_unified_g import source_reader


@torch.inference_mode()
def run(side,baseline,models,refs,readers,stats,out):
    y,trace=held(baseline,side)
    score=source_reader(side,readers,stats)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Invalid source domain")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    base=native_model(side,"QS0",models)
    chunks=[chart(base.prior,v) for v in y.split(12)]
    a,z,coords,feats=zip(*chunks,strict=True)
    a,z,feats=[torch.cat(q) for q in (a,z,feats)]
    frame=tuple(torch.cat(p) for p in zip(*coords,strict=True))
    target=alignment(side,a,x)
    teacher=score(x)
    goal=teacher.argmax(1)
    candidates=[]
    for step in grid():
        v=waveform(move(frame,step.view(1,1,2)))
        candidates.append(v)
    torch.testing.assert_close(candidates[0],a,rtol=2.e-4,atol=4.e-5)
    torch.testing.assert_close(candidates[-1],z,rtol=2.e-4,atol=4.e-5)
    logits=torch.stack([score(v) for v in candidates],1)
    correct=logits.argmax(-1)==goal[:,None]
    first=score(a).argmax(-1)==goal
    p=torch.stack([power(v-target).mean(1) for v in candidates],1)
    dist=F.kl_div(logits.log_softmax(-1),teacher.softmax(-1)[:,None].expand_as(logits),
                  reduction="none").sum(-1)
    inputs=torch.stack(candidates,1)
    # Full nine-action oracle and the restricted diagonal both see the same clean source.
    with out.open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["side","key","scene","n","agree","fix","harm","kl","error",
                         "mean_radius","mean_direction","mean_gap","oracle_hit_any"])
        def measure(key,v,steps):
            pred=score(v)
            hit=pred.argmax(1)==goal
            kld=F.kl_div(pred.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
            for j,scene in enumerate((*VIEWS[1:],"six")):
                sl=slice(50*j,50*j+50) if j<6 else slice(None)
                left,right=steps[sl].unbind(-1)
                writer.writerow([side,key,scene,len(hit[sl]),int(hit[sl].sum()),int((hit&~first)[sl].sum()),
                    int((~hit&first)[sl].sum()),float(kld[sl].mean()),float(power(v[sl]-target[sl]).mean()),
                    float(left.mean()),float(right.mean()),float((left-right).abs().mean()),
                    int(correct[sl].any(1).sum())])
            print(side,key,int(hit.sum()),flush=True)
            f.flush()
        measure("O7",a,torch.zeros(len(x),1,2))
        measure("PM0",z,torch.ones(len(x),1,2))
        for name,chosen in (("ref_mse",p.argmin(1)),("ref_kl_diagonal",4*dist[:,::4].argmin(1)),
                            ("ref_kl",dist.argmin(1))):
            measure(name,inputs[torch.arange(len(x)),chosen],grid()[chosen,None])
        for key in ARMS:
            model=native_model(side,key,models)
            steps=model.surface.choose(model.surface(feats))
            v=waveform(move(frame,steps))
            torch.testing.assert_close(v[:2],model(y[:2]),atol=2.e-5,rtol=1.e-4)
            measure(key,v,steps)


if __name__=="__main__":
    policy()
    run(sys.argv[1],*map(Path,sys.argv[2:]))
