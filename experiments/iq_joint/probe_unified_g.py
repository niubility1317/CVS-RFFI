"""Post-training error decomposition on held source only, never uses any TX truth."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from export_unified_g import native_model
from export_long import held
from fit import policy
import bindings as b
from iq_inverse import power, gradient
from panel import UNIFIED_G_ARMS, FROZEN_GUIDE_ARMS


def source_reader(side,reader_root,stats_root):
    if side not in b.SIDES:
        raise ValueError(side)
    sys.path.insert(0,str(stats_root/"Joint"))
    from identify import lora_features
    tags={"side":"","seed":""}
    reader=torch.jit.load(str(reader_root/(side+"-frozen.pt")),map_location="cpu",_extra_files=tags)
    reader.eval()  # Frozen TorchScript teacher, always under inference_mode.
    if (tags["side"].decode(),int(tags["seed"]))!=(side,2026092701 if side=="wisig" else 2026092702):
        raise ValueError("Wrong reader")
    if side=="lora":
        with np.load(stats_root/"lora-stats.npz",allow_pickle=False) as info:
            stats=info["median"],info["scale"]
    def score(x):
        feats=(torch.from_numpy(lora_features(x.numpy(),*stats)) if side=="lora" else
               torch.view_as_real(x).transpose(1,2).contiguous())
        with torch.jit.optimized_execution(False):
            return torch.cat([reader(batch) for batch in feats.split(10)])
    return score


@torch.inference_mode()
def probe(side,baseline,obs,local,unified,frozen,refs,reader_root,stats_root,out):
    score=source_reader(side,reader_root,stats_root)
    y,trace=held(baseline,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as data:
        if str(data["side"])!=side:
            raise ValueError("Wrong physical reference")
        clean=torch.from_numpy(data["x"])
        signal=torch.from_numpy(data["s"])
    for k,v in ((11,signal),(12,y-signal)):
        torch.testing.assert_close(trace[...,k],power(v).view(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    truth=clean.repeat(6,1) if side=="wisig" else signal
    inp=torch.cat((clean,y))
    known=torch.cat((clean,truth))
    ref_clean=score(clean).repeat(7,1)
    ref_phys=score(known)
    keys=("received","reference","N5","O7","NA13",*UNIFIED_G_ARMS,*FROZEN_GUIDE_ARMS)
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","version","scene","n","mse","difference_mse","complex_gain_error",
                    "orthogonal_mse","agreement_clean","agreement_physical","kl_clean","kl_physical"])
        for key in keys:
            if key=="received":
                z=inp
            elif key=="reference":
                z=known
            else:
                root={"N5":baseline,"O7":obs,"NA13":local}.get(key,unified if key in UNIFIED_G_ARMS else frozen)
                net=native_model(side,key,root).cuda()
                z=torch.cat([net(x.cuda()).cpu() for x in inp.split(16)])
            scores=score(z)
            e=z-known
            gain=(e*known.conj()).sum(1)/power(known).sum(1).clamp_min(1.e-10)
            orth=e-gain[:,None]*known
            mse=power(e).mean(1)
            ratio=power(gain)*power(known).mean(1)
            rest=power(orth).mean(1)
            torch.testing.assert_close(mse,ratio+rest,atol=2e-6,rtol=2e-5)
            diff=power(gradient(e)).mean(1)
            sims=[scores.argmax(1)==t.argmax(1) for t in (ref_clean,ref_phys)]
            kl=[F.kl_div(scores.log_softmax(1),t.softmax(1),reduction="none").sum(1) for t in (ref_clean,ref_phys)]
            for i,scene in enumerate((*b.VIEWS,"six")):
                sl=slice(i*50,(i+1)*50) if i<7 else slice(50,None)
                w.writerow([side,key,scene,len(mse[sl]),
                            *(float(t[sl].mean()) for t in (mse,diff,ratio,rest)),
                            *(int(t[sl].sum()) for t in sims),*(float(t[sl].mean()) for t in kl)])
            f.flush()
            print("HELD",side,key,flush=True)


if __name__=="__main__":
    policy()
    probe(sys.argv[1],*map(Path,sys.argv[2:]))
