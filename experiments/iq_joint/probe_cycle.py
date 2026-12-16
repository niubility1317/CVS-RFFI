"""Held source errors for the new ground-frame objective. No classifier, truth or test input."""
import sys
import csv
from pathlib import Path
import numpy as np
import torch
from bindings import VIEWS
from export_unified_g import native_model,policy
from export_long import held
from cycle_posterior_run import ARMS,phase_match
from cycle_posterior import targets
from wave_consistency import ARMS as WC_ARMS,propagate
from coherent_modes import ARMS as CM_ARMS
from iq_inverse import power


@torch.inference_mode()
def analyze(side,base,original,models,refs,out,*,wave=False,modes=False):
    y,trace=held(base,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as data:
        if str(data["side"])!=side:
            raise ValueError("Wrong side")
        x=torch.from_numpy(data["x"]).repeat(6,1)
        s=torch.from_numpy(data["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(-1),
                                   atol=2.e-6,rtol=2.e-5)
    with out.open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        extra=["reprojection_mse","prior_mse","log_power_mae"] if wave else [
               "relative_path_mae","log_delay_mae","log_power_mae"]
        writer.writerow(["side","version","scene","n","ground_mse","phase_matched_mse",
                         "received_mse","timing_correct",*extra])
        for arm in ("raw","O7",*(WC_ARMS if wave else CM_ARMS if modes else ARMS)):
            info=None
            if arm=="raw":
                z=y
            else:
                model=native_model(side,arm,original if arm=="O7" else models).cuda()
                if arm=="O7":
                    z=torch.cat([model(v.cuda()).cpu() for v in y.split(16)])
                elif wave:
                    from iq_inverse import delay
                    clean=x if side=="wisig" else s
                    target=delay(s,-24) if side=="wisig" else s
                    records=[]
                    for v,g,t,tr in zip(y.split(16),clean.split(16),target.split(16),trace.split(16),strict=True):
                        out,_,logits,predicted,op,stages=model(v.cuda(),aux=True)
                        measure=power(propagate(g.cuda(),op)-t.cuda()).mean(1)
                        prior=power(stages[0]-g.cuda()).mean(1)
                        profile=torch.nn.functional.avg_pool1d(predicted,64,64).transpose(1,2)
                        err=(profile-tr[...,11:13].cuda().clamp_min(1.e-6).log()).abs().mean((1,2))
                        records.append((out.cpu(),logits.cpu(),torch.stack((measure,prior,err),1).cpu()))
                    z,timing,info=[torch.cat(v) for v in zip(*records,strict=True)]
                else:
                    parts=[model(v.cuda(),aux=True) for v in y.split(16)]
                    z,_,timing,estimate=[torch.cat(piece).cpu() for piece in zip(*parts,strict=True)]
                    info=(estimate-targets(trace)).abs()
            for i,scene in enumerate((*VIEWS[1:],"six")):
                sl=slice(i*50,i*50+50) if i<6 else slice(None)
                a,b=z[sl],x[sl]
                measurement=[power(a-b).mean(),power(a-phase_match(b,a)).mean(),power(a-s[sl]).mean()]
                if not all(t.isfinite() for t in measurement):
                    raise FloatingPointError("Nonfinite reconstruction")
                stats=[""]*4
                if info is not None:
                    detail=info[sl].mean(0).tolist() if wave else [
                        info[sl,j:k].mean().item() for j,k in ((0,4),(4,6),(6,8))]
                    stats=[int((timing[sl].argmax(1)==(2 if side=="wisig" else 1)).sum()),*detail]
                writer.writerow([side,arm,scene,len(a),*[v.item() for v in measurement],*stats])
            f.flush()
            print("HELD_METRICS",side,arm,flush=True)


if __name__=="__main__":
    policy()
    analyze(sys.argv[1],*map(Path,sys.argv[2:7]),wave=sys.argv[7:]==["wave"],modes=sys.argv[7:]==["modes"])
