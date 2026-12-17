"""Post-study source diagnostic. Transfer a choice across matched noise interventions."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from action_surface import chart,grid,move
from band_space import waveform
from band_space_data import alignment
from bindings import VIEWS
from export_long import held
from export_unified_g import native_model,policy
from iq_inverse import power
from probe_unified_g import source_reader


def candidates(model,y):
    a,_,frame,features=chart(model.prior,y)
    steps=model.value.decide(model.value(features))
    curves=[waveform(move(frame,v.view(1,1,2))) for v in grid()]
    return a,torch.stack([*curves,waveform(move(frame,steps))],1)


@torch.inference_mode()
def run(side,baseline,models,refs,readers,stats,out):
    y,trace=held(baseline,side)
    score=source_reader(side,readers,stats)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Mismatched source")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        signal=torch.from_numpy(d["s"])
    noise=y-signal
    for col,w in ((11,signal),(12,noise)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    model=native_model(side,"TC1",models).eval()
    clean=score(x)
    label=clean.argmax(1)
    reference=clean.softmax(1)
    # The input to the restorer is always a single noisy waveform. Extra
    # observations only determine which action index to transfer offline.
    def assess(obs,primary=False):
        start,proposals=zip(*(candidates(model,q) for q in obs.split(12)),strict=True)
        responses=torch.cat(proposals)
        logits=torch.stack([score(q.contiguous()) for q in responses.unbind(1)],1)
        kl=F.kl_div(logits.log_softmax(-1),reference[:,None].expand_as(logits),reduction="none").sum(-1)
        if not kl.isfinite().all():
            raise FloatingPointError("Non-finite transfer cost")
        if not primary:
            return kl
        torch.testing.assert_close(responses[:2,-1],model(obs[:2]),atol=2.e-5,rtol=1.e-4)
        target=alignment(side,torch.cat(start),x)
        err=power(responses-target[:,None]).mean(-1)
        return logits.argmax(-1)==label[:,None],kl,err
    hits,loss,error=assess(y,True)
    fixed=assess(signal)
    half=assess(signal+.5*noise)
    gen=torch.Generator().manual_seed(2026122017)
    scale=power(noise).mean(1,True).sqrt()
    twins=torch.stack([assess(signal+scale*torch.randn(y.shape,dtype=y.dtype,generator=gen)) for _ in range(3)])
    ids=torch.arange(len(y))
    choices={"O7":torch.zeros_like(ids),"PM0":torch.full_like(ids,8),"TC1":torch.full_like(ids,9),
             "matched_wave":error.argmin(1),"same_draw":loss.argmin(1),"noise_free":fixed.argmin(1),
             "half_noise":half.argmin(1),"redraw":twins[0].argmin(1),
             "three_redraws":twins.mean(0).argmin(1),"any_hit":hits.int().argmax(1)}
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","rule","scene","n","agree","fix","harm","same_choice_as_original_kl","kl","recoverable","no_candidate"])
        for name,action in choices.items():
            ok=hits[ids,action]
            for j,scene in enumerate((*VIEWS[1:],"six")):
                ix=slice(50*j,50*j+50) if j<6 else slice(None)
                w.writerow([side,name,scene,len(ids[ix]),int(ok[ix].sum()),int((ok&~hits[:,9])[ix].sum()),
                            int((~ok&hits[:,9])[ix].sum()),int(action[ix].eq(choices["same_draw"][ix]).sum()),
                            float(loss[ids,action][ix].mean()),int((~hits[:,9]&hits.any(1))[ix].sum()),
                            int((~hits.any(1))[ix].sum())])
            print(side,name,int(ok.sum()),flush=True)


if __name__=="__main__":
    policy()
    run(sys.argv[1],*map(Path,sys.argv[2:]))
