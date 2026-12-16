"""Factorial source-only intervention on AX8, its trunk and native N5. No target reads."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
from export_long import policy,held,read_net
from gain_probe import read_action
from iq_inverse import power


def diagnostic_cases(native,adapted,received):
    final,_,_,(g,base,dirs)=adapted.training_parts(received)
    weights=F.interpolate(g.transpose(1,2),size=received.size(1),mode="linear",align_corners=False)
    changes=dirs*weights
    torch.testing.assert_close(base+changes.sum(1),final,rtol=2e-5,atol=1e-6)
    x=received/power(received).mean(1,True).clamp_min(1e-12).sqrt()
    z,s,p=native.base.recover(x,True,"",native.repeat)
    a,c=native.context.components(x,z,p)
    z=z+a+c
    moved,_=adapted.path(z,a,c,x,s,p)
    scale=power(received).mean(1,True).clamp_min(1e-12).sqrt()
    return dict(native=native(received),trunk=base,full=final,half=base+.5*(final-base),
                no_prior=final-changes[:,0],no_observed=final-changes[:,1],
                no_repeat=final-changes[:,2],only_repeat=base+changes[:,2],
                transplant=moved*scale)


@torch.inference_mode()
def probe(original,ref_root,actions,student_root,out):
    sys.path.insert(0,str(student_root/"Joint"))
    from identify import lora_features
    for side in b.SIDES:
        tags={"side":"","seed":""}
        reader=torch.jit.load(str(out/(side+"-frozen.pt")),map_location="cpu",_extra_files=tags).eval()
        if (tags["side"].decode(),int(tags["seed"]))!=(side,2026092701 if side=="wisig" else 2026092702):
            raise ValueError("Incorrect frozen classifier")
        y,_=held(original,side)
        if side=="lora":
            with np.load(student_root/"lora-stats.npz",allow_pickle=False) as f:
                stats=f["median"],f["scale"]
        with np.load(ref_root/(side+"-ref.npz"),allow_pickle=False) as f:
            if str(f["side"])!=side:
                raise ValueError("Incorrect source reference")
            clean=torch.from_numpy(f["x"])
            target=clean.repeat(6,1) if side=="wisig" else torch.from_numpy(f["s"])

        def score(z):
            u=(torch.from_numpy(lora_features(z.numpy(),*stats)) if side=="lora" else
               torch.view_as_real(z).transpose(1,2).contiguous())
            with torch.jit.optimized_execution(False):
                return torch.cat([reader(v) for v in u.split(10)])

        truth=score(clean)
        reference=truth.repeat(7,1)
        y=torch.cat([clean,y])
        target=torch.cat([clean,target])
        model=read_action(actions,side,"AX8").cuda()
        native=read_net(original,side,"Z0" if side=="wisig" else "N5").cuda()
        all_cases={}
        for packet in y.split(10):
            for name,z in diagnostic_cases(native,model,packet.cuda()).items():
                all_cases.setdefault(name,[]).append(z.cpu())
        for name,waves in all_cases.items():
            z=torch.cat(waves)
            pred=score(z)
            if not pred.isfinite().all():
                raise ValueError("Invalid diagnostic")
            kl=F.kl_div(pred.log_softmax(1),reference.softmax(1),reduction="none").sum(1)
            agree=pred.argmax(1)==reference.argmax(1)
            err=power(z-target).mean(1)
            with (out/(side+"-held-branch.csv")).open("a" if name!="native" else "x",
                              encoding="utf8",newline="") as f:
                w=csv.writer(f)
                if name=="native":
                    w.writerow(["side","mode","view","n","agreement","kl","mse","edit_pct"])
                for i,view in enumerate((*b.VIEWS,"six")):
                    sl=slice(i*50,i*50+50) if i<7 else slice(50,None)
                    w.writerow([side,name,view,len(z[sl]),int(agree[sl].sum()),float(kl[sl].mean()),
                                float(err[sl].mean()),float(100*power(z[sl]-y[sl]).mean(1).sqrt().median())])
            print(side,name,int(agree[50:].sum()),float(kl[50:].mean()),flush=True)


if __name__=="__main__":
    policy()
    probe(*map(Path,sys.argv[1:]))
