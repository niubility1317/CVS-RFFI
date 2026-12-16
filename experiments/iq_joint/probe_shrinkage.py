"""Held-source response to error shrinkage. No test input or identity labels."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from export_unified_g import native_model,policy
from export_long import held
from probe_unified_g import source_reader
from iq_inverse import power
from coherent_consensus import phase_tie
from bindings import VIEWS


@torch.inference_mode()
def probe(side,base,models,refs,reader,stats,out):
    score=source_reader(side,reader,stats)
    y,trace=held(base,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Wrong held bank")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(-1),rtol=2.e-5,atol=2.e-6)
    net=native_model(side,"PM0",models).cuda()
    items=[net.represent(v.cuda()) for v in y.split(16)]
    a,terms,weights=[torch.cat(row).cpu() for row in zip(*items,strict=True)]
    delta=(terms*(weights@net.coef.cpu())[:,:,None]).sum(1)
    target=x if side=="wisig" else phase_tie(a,x,torch.zeros(len(a),1))[0]
    energy=power(delta).view(len(y),-1,64).mean(2)
    corr=(delta*(target-a).conj()).real.view(len(y),-1,64).mean(2)
    alpha=(corr/(energy+1.e-6)).clamp(0,1)
    global_alpha=(corr.sum(1)/(energy.sum(1)+1.e-6)).clamp(0,1)
    teacher=score(x)
    ref=teacher.argmax(1)
    original=score(a).argmax(1)==ref
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","method","scene","n","agree","plus","minus","kl","err","true_power","mean_step"])
        for method,step in (("O7",0.),("quarter",.25),("half",.5),("PM0",1.),
                            ("oracle_packet",global_alpha[:,None]),("oracle_block",alpha.repeat_interleave(64,1))):
            z=a+step*delta
            logits=score(z)
            right=logits.argmax(1)==ref
            loss=F.kl_div(logits.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
            for i,scene in enumerate((*VIEWS[1:],"six")):
                sl=slice(i*50,i*50+50) if i<6 else slice(None)
                row=[side,method,scene,len(y[sl]),int(right[sl].sum()),int((right&~original)[sl].sum()),
                     int((original&~right)[sl].sum()),float(loss[sl].mean()),float(power(z[sl]-target[sl]).mean()),
                     float(trace[sl,:,12].mean()),float(step[sl].mean()) if torch.is_tensor(step) else step]
                w.writerow(row)
                if scene=="six":
                    print(*row,flush=True)


if __name__=="__main__":
    policy()
    probe(sys.argv[1],*map(Path,sys.argv[2:]))
