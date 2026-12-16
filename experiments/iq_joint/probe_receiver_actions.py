"""Frozen held-source diagnostics: state estimation, shrinkage and receiver correction."""
from pathlib import Path
import csv
import sys

import numpy as np
import torch
import bindings as b
from export_long import held
from fit import policy
from iq_inverse import power
from noise_action_run import ARMS, centered, oracle_fraction, physical_targets, frame_energy
from probe_physical_rank import model


def score(pred,target,original,corrected,truth):
    def r2(a,c):
        return float(1-(a-c).square().sum()/(c-c.mean()).square().sum())
    e0=frame_energy(original-truth,64)
    e1=frame_energy(corrected-truth,64)
    return [r2(pred,target),r2(centered(pred),centered(target)),
            float(e0.mean()),float(e1.mean()),float(100*(1-e1.mean()/e0.mean())),
            float(100*(e1<e0).float().mean()),float(100*(e1>e0).float().mean()),
            float(100*(power(corrected-original).mean()/power(original).mean()).sqrt())]


@torch.inference_mode()
def profile(artifacts,baseline,refs,out):
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","arm","scope","n","noise_r2","noise_centered_r2","initial_mse",
                    "corrected_mse","mse_reduction_pct","better_blocks_pct","worse_blocks_pct",
                    "correction_rms_pct","average_rho","average_oracle","rho_mae"])
        for side in b.SIDES:
            y,trace=held(baseline,side)
            with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as ref:
                if str(ref["side"])!=side:
                    raise ValueError("Wrong reference packet side")
                truth=torch.from_numpy(ref["s"])
            for k,v in ((11,truth),(12,y-truth)):
                torch.testing.assert_close(trace[...,k],frame_energy(v,64),rtol=2.e-5,atol=2.e-6)
            target=physical_targets(trace,4)[...,1]
            for key in ARMS:
                net=model(artifacts,side,key)
                estimates=[]
                for chunk in y.split(16):
                    _,s,_,(q,parts,_,_,base)=net.training_parts(chunk.cuda())
                    pack=[q[...,1],base,s]
                    if parts is not None:
                        pack.extend((parts[1],parts[2]))
                    estimates.append([t.cpu() for t in pack])
                pred,base,s,*extra=[torch.cat(items) for items in zip(*estimates)]
                if not all(t.isfinite().all() for t in (pred,base,s,*extra)):
                    raise ValueError("Nonfinite model estimate")
                if extra:
                    d,rho=extra
                    oracle=oracle_fraction(d,target)
                for i,scope in enumerate(("six",*b.VIEWS[1:])):
                    sl=slice(50*(i-1),50*i) if i else slice(None)
                    vals=score(pred[sl],target[sl],base[sl],s[sl],truth[sl])
                    tail=["","",""]
                    if extra:
                        a,c=rho[sl],oracle[sl]
                        tail=[float(a.mean()),float(c.mean()),float((a-c).abs().mean())]
                    w.writerow([side,key,scope,len(s[sl]),*vals,*tail])
                f.flush()
                print("PROFILED",side,key,flush=True)


if __name__=="__main__":
    policy()
    profile(*map(Path,sys.argv[1:]))
