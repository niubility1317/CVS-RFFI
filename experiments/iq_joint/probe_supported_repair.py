"""Verify the learned action/no-action support on separate same-side held U packets."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from action_surface import chart,move
from band_space import waveform
from bindings import VIEWS
from export_long import held
from export_unified_g import native_model,policy
from iq_inverse import power
from probe_unified_g import source_reader
from supported_repair import ARMS


@torch.inference_mode()
def run(side,baseline,models,refs,readers,stats,out,*,keys=ARMS):
    y,trace=held(baseline,side)
    score=source_reader(side,readers,stats)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Wrong source")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    base=native_model(side,keys[0],models)
    chunks=[chart(base.prior,v) for v in y.split(12)]
    a,z,coords,feats=zip(*chunks,strict=True)
    a,z,feats=[torch.cat(q) for q in (a,z,feats)]
    frame=tuple(torch.cat(q) for q in zip(*coords,strict=True))
    teacher=score(x)
    label=teacher.argmax(1)
    first=score(a).argmax(1)==label
    snr=10.*torch.log10(trace[...,11].mean(1)/trace[...,12].mean(1).clamp_min(1.e-8))
    masks=[("six",slice(None)),("below10",snr<10),("10to20",(snr>=10)&(snr<20)),("atleast20",snr>=20)]
    masks.extend((q,slice(50*j,50*j+50)) for j,q in enumerate(VIEWS[1:]))
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","key","scene","n","agree","fix","harm","kl","support","mean_radius",
                    "mean_direction","edit_relative_to_O7","forced_agree","forced_to_right","forced_to_wrong"])
        for key in keys:
            m=native_model(side,key,models)
            inputs=m.value.augment(frame,feats) if hasattr(m.value,"augment") else feats
            heads=m.value(inputs)
            raw=m.value.decide(heads,True)
            step=m.value.decide(heads)
            support=heads[-1].sigmoid().mean(0) if m.value.rule else torch.ones_like(step[...,:1])
            restored=waveform(move(frame,step))
            torch.testing.assert_close(restored[:2],m(y[:2]),atol=2.e-5,rtol=1.e-4)
            forced=score(waveform(move(frame,raw))).argmax(1)==label
            logits=score(restored)
            dist=F.kl_div(logits.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
            hit=logits.argmax(1)==label
            edit=(power(restored-a).mean(1)/power(a).mean(1).clamp_min(1.e-8)).sqrt()
            for name,u in masks:
                if len(hit[u]):
                    w.writerow([side,key,name,len(hit[u]),int(hit[u].sum()),int((hit&~first)[u].sum()),
                                int((~hit&first)[u].sum()),float(dist[u].mean()),float(support[u].mean()),
                                float(step[u,:,0].mean()),float(step[u,:,1].mean()),float(edit[u].mean()),
                                int(forced[u].sum()),int((hit&~forced)[u].sum()),int((~hit&forced)[u].sum())])
            print(side,key,int(hit.sum()),flush=True)
            f.flush()


if __name__=="__main__":
    policy()
    if sys.argv[1]=="--temporal":
        from temporal_critic import ARMS as temporal
        run(sys.argv[2],*map(Path,sys.argv[3:]),keys=temporal)
    elif sys.argv[1]=="--repeated":
        from repeated_benefit import ARMS as repeated
        run(sys.argv[2],*map(Path,sys.argv[3:]),keys=repeated)
    else:
        run(sys.argv[1],*map(Path,sys.argv[2:]))
