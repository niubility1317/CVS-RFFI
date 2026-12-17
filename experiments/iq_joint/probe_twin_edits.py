"""Where do edits improve the teacher agreement and where do they undo abstention?"""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from action_surface import chart,move,waveform
from export_long import held
from export_unified_g import native_model,policy
from iq_inverse import power
from probe_unified_g import source_reader
from twin_residual import ARMS


@torch.inference_mode()
def run(side,source,models,refs,readers,stats,out):
    y,trace=held(source,side)
    score=source_reader(side,readers,stats)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Mismatched source")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    parent=native_model(side,ARMS[0],models).parent
    chunks=[chart(parent.prior,q) for q in y.split(12)]
    left,right,frames,features=zip(*chunks,strict=True)
    frame=tuple(torch.cat(q) for q in zip(*frames,strict=True))
    pred=parent.value(torch.cat(features))
    steps=parent.value.decide(pred)
    count=(pred[2]>=0).sum(0).flatten()
    anchor=waveform(move(frame,steps))
    waves=torch.stack((y,torch.cat(left),torch.cat(right),anchor),1)
    estimates=[anchor]
    for key in ARMS:
        net=native_model(side,key,models)
        z=torch.cat([net.editor(w,t)[0] for w,t in zip(waves.split(12),steps.split(12),strict=True)])
        torch.testing.assert_close(z[:2],net(y[:2]),atol=2.e-5,rtol=1.e-4)
        estimates.append(z)
    labels=score(x)
    logits=torch.stack([score(z) for z in estimates],1)
    agrees=logits.argmax(2)==labels.argmax(1)[:,None]
    divergence=F.kl_div(logits.log_softmax(-1),labels.softmax(-1)[:,None].expand_as(logits),
                        reduction="none").sum(-1)
    edits=torch.stack([(power(z-anchor).mean(1)/power(anchor).mean(1).clamp_min(1.e-8)).sqrt() for z in estimates],1)
    row=torch.arange(len(y))
    choices={name:torch.full_like(row,i) for i,name in enumerate(("TC1",*ARMS))}
    choices["min_reference_kl"]=divergence.argmin(1)
    choices["any_match"]=agrees.int().argmax(1)
    snr=10.*torch.log10(trace[...,11].mean(1)/trace[...,12].mean(1).clamp_min(1.e-8))
    groups={"all":count>=0,"none":count==0,"partial":(count>0)&(count<5),"full":count==5,
            "below10":snr<10,"10to20":(snr>=10)&(snr<20),"atleast20":snr>=20}
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","rule","group","n","anchor","agree","fix","harm","avg_kl","edit_rms_pct"])
        for name,i in choices.items():
            ok=agrees[row,i]
            for group,keep in groups.items():
                if keep.any():
                    w.writerow([side,name,group,int(keep.sum()),int(agrees[keep,0].sum()),int(ok[keep].sum()),
                                int((keep&ok&~agrees[:,0]).sum()),int((keep&~ok&agrees[:,0]).sum()),
                                float(divergence[row,i][keep].mean()),float(100*edits[row,i][keep].mean())])
            print(side,name,int(ok.sum()),flush=True)


if __name__=="__main__":
    policy()
    run(sys.argv[1],*map(Path,sys.argv[2:]))
