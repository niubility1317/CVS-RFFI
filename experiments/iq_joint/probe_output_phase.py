"""Separate global phase, lost innovations and residual additive noise on source only."""
from pathlib import Path
import csv
import sys
import numpy as np
import torch
from torch.nn import functional as F
from export_unified_g import native_model,policy
from export_long import held
from iq_inverse import power,delay
from cycle_posterior_run import phase_match
from probe_unified_g import source_reader
from bindings import VIEWS


@torch.inference_mode()
def compare(side,baseline,obs,models,refs,reader_root,stats_root,key,out):
    score=source_reader(side,reader_root,stats_root)
    y,trace=held(baseline,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as data:
        if str(data["side"])!=side:
            raise ValueError("Mismatched source side")
        x=torch.from_numpy(data["x"]).repeat(6,1)
        s=torch.from_numpy(data["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).view(len(w),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    def evaluate(arm,root):
        model=native_model(side,arm,root).cuda()
        return torch.cat([model(a.cuda()).cpu() for a in y.split(16)])
    z=evaluate(key,models)
    o=evaluate("O7",obs)
    candidates={"observed":y,"O7":o,"native":z,
                "align_to_observed":phase_match(z,delay(y,-24) if side=="wisig" else y),
                "oracle_phase":phase_match(z,x),"O7_oracle_phase":phase_match(o,x),
                "oracle_25pct_reference":.75*z+.25*phase_match(x,z),
                "oracle_50pct_reference":.50*z+.50*phase_match(x,z),
                "oracle_ground_at_output_phase":phase_match(x,z),
                "oracle_reception":s}
    target=score(x)
    with out.open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["side","arm","experiment","scene","n","agreement","kl","mse","shape_error"])
        for name,w in candidates.items():
            logits=score(w)
            agree=logits.argmax(1)==target.argmax(1)
            kl=F.kl_div(logits.log_softmax(1),target.softmax(1),reduction="none").sum(1)
            for i,scene in enumerate((*VIEWS[1:],"six")):
                sl=slice(i*50,i*50+50) if i<6 else slice(None)
                m=power(w[sl]-x[sl]).mean().item()
                shape=power(w[sl]-phase_match(x[sl],w[sl])).mean().item()
                writer.writerow([side,key,name,scene,len(w[sl]),int(agree[sl].sum()),float(kl[sl].mean()),m,shape])
            print(side,key,name,int(agree.sum()),float(kl.mean()),flush=True)


if __name__=="__main__":
    policy()
    compare(sys.argv[1],*map(Path,sys.argv[2:8]),sys.argv[8],Path(sys.argv[9]))
