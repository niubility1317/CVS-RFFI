"""Decompose a trained residual model on held source pairs only."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from bindings import VIEWS
from export_long import held
from export_unified_g import native_model, policy
from iq_inverse import power
from joint_residual_run import ARMS
from residual_fit import system, correlations, correction, WIDTH


def compare_risk(a,b):
    a,b=a.flatten().double(),b.flatten().double()
    a,b=a-a.mean(),b-b.mean()
    norm=a.norm()*b.norm()
    return float((a@b)/norm) if norm>0 else ""


@torch.inference_mode()
def decompose(side,base,models,refs,out):
    y,trace=held(base,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as data:
        if str(data["side"])!=side:
            raise ValueError("Wrong source")
        x=torch.from_numpy(data["x"])
        s=torch.from_numpy(data["s"])
    for idx,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,idx],power(w).reshape(len(w),-1,WIDTH).mean(-1),
                                   atol=2.e-6,rtol=2.e-5)
    truth=x.repeat(6,1) if side=="wisig" else s
    with out.open("x",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["side","version","scene","n_packets","no_joint_mse","proposal_mse",
                         "output_mse","reference_fit_mse","blocks_improved_pct","inner_pearson",
                         "benefit_pearson","predicted_multiplier"])
        for key in ARMS[1:]:
            model=native_model(side,key,models).cuda()
            layer=model.path.joint
            result=[]
            for v,t in zip(y.split(12),truth.split(12),strict=True):
                v,t=v.cuda(),t.cuda()
                z,s_hat,timing,(local,info)=model.training_parts(v)
                z0,unit,inner,candidate,score=info
                torch.testing.assert_close(z0,model(v,omit="joint"),atol=2e-5,rtol=1e-4)
                torch.testing.assert_close(z,model(v),atol=2e-5,rtol=1e-4)
                error=(t-z0).reshape_as(candidate)
                target=correlations(unit,t-z0).clamp(-.15,.15)
                fit=correction(system(z0,s_hat,timing,local),target,layer.limits,"joint")
                before=power(error).mean(-1)
                proposed=power(error-candidate).mean(-1)
                actual=power(t-z).reshape_as(error).mean(-1)
                ideal=power(error-fit).mean(-1)
                benefit=(before-proposed)/(before+.002)
                gain=.2+.8*score.sigmoid() if layer.risk else torch.ones_like(before)
                result.append([w.cpu() for w in (before,proposed,actual,ideal,benefit,gain,target,inner)])
            columns=[torch.cat(v) for v in zip(*result,strict=True)]
            if not all(v.isfinite().all() for v in columns):
                raise FloatingPointError(key)
            for i,scene in enumerate((*VIEWS[1:],"six")):
                sl=slice(i*50,i*50+50) if i<6 else slice(None)
                pre,raw,post,ideal,benefit,gain,target,inner=[v[sl] for v in columns]
                writer.writerow([side,key,scene,len(pre),*[a.mean().item() for a in (pre,raw,post,ideal)],
                                 (post<pre).float().mean().item()*100,
                                 compare_risk(inner,target) if layer.kind!="direct" else "",
                                 compare_risk(gain,benefit) if layer.risk else "",gain.mean().item()])
            stream.flush()
            print("DECOMPOSED",side,key,flush=True)


if __name__=="__main__":
    policy()
    decompose(sys.argv[1],*map(Path,sys.argv[2:]))
