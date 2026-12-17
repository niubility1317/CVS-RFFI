"""Held source probe: separate identity sensitivity from the ability to rank repairs."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

from action_surface import chart,grid,move
from band_space import waveform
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
            raise ValueError("Mismatched source")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    net=native_model(side,"PV1",models)
    chunks=[chart(net.prior,v) for v in y.split(12)]
    a,z,coords,feats=zip(*chunks,strict=True)
    a,z,feats=[torch.cat(q) for q in (a,z,feats)]
    frame=tuple(torch.cat(q) for q in zip(*coords,strict=True))
    pred=net.value(feats)
    step=net.value.decide(pred)
    pv=waveform(move(frame,step))
    clean=score(x)
    goal=clean.argmax(1)
    values=torch.stack([score(waveform(move(frame,u.view(1,1,2)))) for u in grid()],1)
    points=torch.cat((values,score(pv)[:,None]),1)
    p=points.softmax(-1)
    cls=p.argmax(-1)
    correct=cls==goal[:,None]
    stable=cls.eq(cls[:,:1]).all(1)
    bins=torch.arange(len(y))
    kl=F.kl_div(points.log_softmax(-1),clean.softmax(-1)[:,None].expand_as(points),
                reduction="none").sum(-1)
    confidence=p.amax(-1)
    margin=points.topk(2,-1).values.diff(dim=-1).squeeze(-1).neg()
    consensus=(p*p.mean(1,True)).sum(-1)
    targets={"O7":torch.zeros_like(goal),"PM0":torch.full_like(goal,8),"PV1":torch.full_like(goal,9),
             "max_confidence":confidence.argmax(1),"largest_gap":margin.argmax(1),
             "consensus":consensus.argmax(1),"ref_kl":kl.argmin(1),
             "ref_hit":correct.int().argmax(1)}
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","method","scene","n","agree","fixed","lost","kl","different_labels",
                    "repairable","protected_at_risk","all_wrong","mean_support"])
        for method,k in targets.items():
            actual=correct[bins,k]
            for j,scene in enumerate((*VIEWS[1:],"six")):
                ix=slice(50*j,50*j+50) if j<6 else slice(None)
                w.writerow([side,method,scene,len(actual[ix]),int(actual[ix].sum()),
                            int((actual&~correct[:,9])[ix].sum()),int((~actual&correct[:,9])[ix].sum()),
                            float(kl[bins,k][ix].mean()),int((~stable[ix]).sum()),
                            int((correct.any(1)&~correct[:,9])[ix].sum()),int((~correct.all(1)&correct[:,9])[ix].sum()),
                            int((~correct.any(1))[ix].sum()),float(pred[2][:,ix].sigmoid().mean())])
            print(method,int(actual.sum()),int((~stable).sum()),flush=True)


if __name__=="__main__":
    policy()
    run(sys.argv[1],*map(Path,sys.argv[2:]))
