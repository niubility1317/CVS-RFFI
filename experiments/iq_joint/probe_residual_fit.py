"""Source-only attainable correction diagnostic. No target IQ or IDs."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from export_unified_g import native_model, policy
from export_long import held
from residual_fit import system, correlations, correction, LIMITS
from iq_inverse import power
from bindings import VIEWS


@torch.inference_mode()
def probe(side,base,root,refs,out):
    model=native_model(side,"UG16",root).cuda()
    y,trace=held(base,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as data:
        if str(data["side"])!=side:
            raise ValueError("Wrong side")
        clean=torch.from_numpy(data["x"])
        signal=torch.from_numpy(data["s"])
    for i,w in ((11,signal),(12,y-signal)):
        torch.testing.assert_close(trace[...,i],power(w).reshape(len(w),-1,64).mean(-1),
                                   rtol=2.e-5,atol=2.e-6)
    truth=clean.repeat(6,1) if side=="wisig" else signal
    cap=torch.tensor(LIMITS,device="cuda")
    loss=[]
    for x,t in zip(y.split(12),truth.split(12),strict=True):
        z,s,timing,state=model.training_parts(x.cuda())
        err=t.cuda()-z
        parts=system(z,s,timing,state)
        inner=correlations(parts[2],err).clamp(-.15,.15)
        scores=[power(err).mean(1)]
        for kind in ("diagonal","joint"):
            dz=correction(parts,inner,cap,kind).flatten(1)
            scores.append(power(err-dz).mean(1))
        loss.append(torch.stack(scores,1).cpu())
    loss=torch.cat(loss)
    if not loss.isfinite().all():
        raise FloatingPointError("Nonfinite oracle")
    with out.open("x",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["side","scene","n","base_mse","diagonal_mse","joint_mse","joint_better"])
        for i,scene in enumerate((*VIEWS[1:],"six")):
            a=loss[i*50:i*50+50] if i<6 else loss
            row=[side,scene,len(a),*a.mean(0).tolist(),int((a[:,2]<a[:,1]).sum())]
            writer.writerow(row)
            print(*row,flush=True)


if __name__=="__main__":
    policy()
    probe(sys.argv[1],*map(Path,sys.argv[2:]))
