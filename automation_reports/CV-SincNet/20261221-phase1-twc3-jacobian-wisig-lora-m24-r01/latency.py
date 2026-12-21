"""Interleaved B=1 recovery latency. Synthetic IQ only. No reader or evaluation packets."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
import dcr4_front as front
import dcr4_blocks as blocks
import dcr4_tied as tied
import dcr4_rank as rank
from twc_periodic import PeriodicStudent
import tca_compact as compact

SEED = 2026122120
WARMUP = 6
REPEATS = 36


def restore(directory,side,n):
    cfg = json.loads((directory/"model.json").read_text(encoding="utf-8"))
    key = cfg["key"]
    if key=="DCR4":
        net = front.base.build("DGD0",key,n)
    elif key=="TWC12":
        net = tied.build(key,"ECA3",n)
    elif key=="PWC10":
        net = PeriodicStudent(key)
    elif key=="TCA6":
        net = front.build(key,"DCR4",n)
    elif key=="ECA3":
        net = front.build(key,"TCA6",n)
    elif key.startswith("WCA"):
        net = blocks.build(key,"TCA6","ECA3",n)
    elif key.startswith("RCA"):
        net = rank.build(key,cfg["parent_key"],n)
    elif key=="QKD4":
        net = compact.student()
        net.n = n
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
        assert len(models)==len(a.folders) and "DCR4" in models
        keys = list(models)
        times = {key:[] for key in keys}
        with torch.nn.utils.parametrize.cached():
            # Pre-allocate the signal workspace before measuring additional cache.
            for key in keys:
                if key!="TWC12":
                    models[key](signals[0])
            torch.cuda.synchronize()
            memory = torch.cuda.memory_allocated()
            models["TWC12"](signals[0])
            torch.cuda.synchronize()
            cache_bytes = torch.cuda.memory_allocated()-memory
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
        baseline = np.median(times["DCR4"])
        for k,v in times.items():
            median = np.median(v)
            results.append(dict(side=side,model=k,g_median_ms=round(median,6),
                                g_p95_ms=round(np.percentile(v,95),6),
                                median_change_percent=round(100*(median/baseline-1),5),
                                repeats=REPEATS,warmup=WARMUP,batch=1,seed=SEED,
                                cache_delta_bytes=cache_bytes if k=="TWC12" else 0,
                                gpu=gpu,torch=torch.__version__,input="synthetic_complex64"))
        del models
    for path,rows in (("latency.csv",results),("latency_trials.csv",raw)):
        with (a.out/path).open("x",encoding="utf8",newline="") as f:
            dst = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            dst.writeheader()
            dst.writerows(rows)
    print(json.dumps(results))


if __name__=="__main__":
    main()
