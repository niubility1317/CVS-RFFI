"""Interleaved B=1 recovery latency. Synthetic IQ only. No reader or evaluation packets."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
import dcr4_front as front
from twc_multipath import MultipathStudent
from twc_periodic import PeriodicStudent

SEED = 2026122120
WARMUP = 6
REPEATS = 36


def restore(directory,side,n):
    cfg = json.loads((directory/"model.json").read_text(encoding="utf-8"))
    key = cfg["key"]
    if key.startswith("PGE"):
        from pagr_edit_balance import EditBalance
        net = EditBalance(key,n)
    elif key=="DCR4":
        net = front.base.build("DGD0",key,n)
    elif key.startswith("BAG"):
        from btl1_adaptive import Adaptive
        net = Adaptive(key,n)
    elif key.startswith("BLR"):
        from btl1_residual import Student
        net = Student(key,n)
    elif key.startswith("BTL"):
        from btf23_factor import Factor
        net = Factor(key,n)
    elif key.startswith("BST"):
        from bridge_student import Student
        net = Student(key,n)
    elif key.startswith("BTR"):
        from btf23_transfer import Transfer
        net = Transfer(key,n)
    elif key.startswith("BTF"):
        from rca5_field_bridge import FieldBridge
        net = FieldBridge(key,n)
    elif key=="RCA5":
        from dcr4_rank import build
        net = build(key,"ECA3",n)
    elif key=="PWC10":
        net = PeriodicStudent(key)
    elif key.startswith("MPA"):
        net = MultipathStudent(key)
    else:
        raise ValueError(key)
    weights = torch.load(directory/f"{side}-{key}.pt",map_location="cpu",weights_only=True)
    net.load_state_dict(weights,strict=True)
    assert sum(p.numel() for p in net.parameters())==cfg["parameters"]
    return key,net.eval().requires_grad_(False).cuda()


@torch.no_grad()
def main():
    args = argparse.ArgumentParser()
    args.add_argument("folders",type=Path,nargs="+")
    args.add_argument("--out",type=Path,required=True)
    a = args.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name()
    results,raw = [],[]
    for side,n in (("wisig",256),("lora",8192)):
        gen = torch.Generator().manual_seed(SEED)
        signals = torch.randn(WARMUP+REPEATS,1,n,dtype=torch.complex64,generator=gen).cuda()
        models = dict(restore(d,side,n) for d in a.folders)
        assert len(models)==len(a.folders) and "BAG42" in models
        keys = list(models)
        times = {key:[] for key in keys}
        for j,y in enumerate(signals):
            i = j%len(keys)
            for key in keys[i:]+keys[:i]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = models[key](y)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter()-start)*1000
                assert out.shape==y.shape and out.isfinite().all()
                if j>=WARMUP:
                    times[key].append(elapsed)
                    raw.append(dict(side=side,model=key,trial=j-WARMUP+1,ms=elapsed))
        baseline = np.median(times["BAG42"])
        for k,v in times.items():
            median = np.median(v)
            results.append(dict(side=side,model=k,g_median_ms=round(median,6),
                                g_p95_ms=round(np.percentile(v,95),6),
                                median_change_percent=round(100*(median/baseline-1),5),
                                repeats=REPEATS,warmup=WARMUP,batch=1,seed=SEED,
                                gpu=gpu,torch=torch.__version__,input="synthetic_complex64"))
        del models
    for path,rows in (("winner_latency.csv",results),("winner_trials.csv",raw)):
        with (a.out/path).open("x",encoding="utf8",newline="") as f:
            dst = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            dst.writeheader()
            dst.writerows(rows)
    print(json.dumps(results))


if __name__=="__main__":
    main()
