"""Offline source-only gain intervention on N5 and its action continuations."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
import bindings as b
from iq_inverse import power
from action_n5 import ActionN5,ARMS
from action_run import SEED,STEPS,WISIG_PARENT
from many import RUN as LORA_PARENT
from export_long import read_net,held,policy
from fit import load


def read_action(root,side,arm):
    folder=root/side/arm
    frozen=b.read(folder/"frozen.json")
    src=b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side
    parent=b.RUNS/WISIG_PARENT/side/"Z0" if side=="wisig" else b.RUNS/LORA_PARENT/side/"N5"
    keys=("side","stage","source","parent","seed","steps","reader_seed","target_reads","U_label_reads")
    if tuple(frozen[k] for k in keys)!=(side,arm,src.as_posix(),parent.as_posix(),SEED,STEPS[side],
                                       2026092701 if side=="wisig" else 2026092702,0,0):
        raise ValueError("Mismatched action continuation")
    if arm.startswith("AX"):
        from gain_anchor_run import AnchorStudy, UnitN5
        main=AnchorStudy(arm).arm
        if not frozen["f_updated"] or not frozen["labelled_identity_updates"]:
            raise ValueError("Expected a matched student")
        net=UnitN5("AF0" if main=="AF8" else main)
    else:
        net=ActionN5(arm)
    return load(folder/"final.pt",net).eval().requires_grad_(False)


def rms(x):
    return power(x).mean(1).sqrt()


@torch.inference_mode()
def analyze(base_root,reference_root,action_root,writer):
    for side in b.SIDES:
        y,trace=held(base_root,side)
        with np.load(reference_root/(side+"-ref.npz"),allow_pickle=False) as f:
            if str(f["side"])!=side:
                raise ValueError("Wrong side")
            clean=torch.from_numpy(f["x"]).cuda()
            rx=torch.from_numpy(f["s"]).cuda()
        y=y.cuda()
        signal=clean.repeat(6,1) if side=="wisig" else rx
        x=torch.cat([clean,y])
        reference=torch.cat([clean,signal])
        groups=torch.arange(len(x),device=x.device)//len(clean)
        for key in ("N5",*ARMS):
            model=(read_net(base_root,side,"Z0" if side=="wisig" else key) if key=="N5" else
                   read_action(action_root,side,key)).cuda()
            def forward(v,omit=""):
                return torch.cat([model(t,omit=omit) for t in v.split(16)])
            z=forward(x)
            no_head=forward(x,"path") if key not in ("N5","AF0") else z
            for name,scale in [("original",torch.ones_like(rms(x))),("unit",1/rms(x)),
                    ("small",torch.full_like(rms(x),1.0015)),
                    ("lower",torch.full_like(rms(x),.9)),("higher",torch.full_like(rms(x),1.1))]:
                v=z if name=="original" else forward(x*scale[:,None])/scale[:,None]
                edit=100*rms(v-x)/rms(x)
                drift=100*rms(v-z)/rms(z)
                mse=power(v-reference).mean(1)
                delta=100*rms(z-no_head)/rms(z)
                values=torch.stack([rms(x).square(),edit,drift,mse,delta],1).cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite intervention")
                for j,scene in enumerate((*b.VIEWS,"six")):
                    rows=values[(groups==j if j<7 else groups>0).cpu().numpy()]
                    writer.writerow([side,key,scene,name,len(rows),*np.percentile(rows[:,0],[5,50,95]),
                                    *np.percentile(rows[:,1],[50,95]),*np.percentile(rows[:,2],[50,95,100]),
                                    rows[:,3].mean(),*np.percentile(rows[:,4],[50,95])])
            print(side,key,flush=True)


if __name__=="__main__":
    policy()
    base,ref,latest=map(Path,sys.argv[1:])
    with (latest/"gain-intervention.csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["side","arm","view","intervention","n","power_p05","power_p50","power_p95",
                         "edit_p50","edit_p95","drift_p50","drift_p95","drift_max","mse","head_p50","head_p95"])
        analyze(base,ref,latest,writer)
