"""Check privileged-parameter learning and export two predeclared single-packet restorers."""
from pathlib import Path
import csv
import json
import shutil
import sys
import time
import numpy as np
import torch
import bindings as b
from fit import load, policy
from measurement import RUN as S3_RUN
from many import LONG_STEPS, SEED, Many
from medium import model
from path_n5 import PathN5, scaled_targets
from physical_traces import FIELDS


def read_net(root, side, key):
    folder = root/side/key
    cfg = b.read(folder/"frozen.json")
    src = (b.RUNS/b.RX_RUN if side=="wisig" else b.LEGACY_PARENT)/side
    parent = src/"RX3" if side=="wisig" else b.RUNS/S3_RUN/side/"S3"
    expected = (side,key,SEED,LONG_STEPS[side],6000,src.as_posix(),parent.as_posix(),
                2026092701 if side=="wisig" else 2026092702,True,0,0)
    keys = ("side","stage","seed","steps","base_steps","source","parent",
            "reader_seed","teacher","target_reads","U_label_reads")
    if tuple(cfg[k] for k in keys)!=expected:
        raise ValueError(f"Inconsistent {side}/{key} provenance")
    net = model("U3") if key=="Q6" else Many("N5") if key=="N5" else PathN5(key)
    return load(folder/"final.pt",net).eval().requires_grad_(False)


def held(root,side):
    with np.load(root/(side+"-held.npz"),allow_pickle=False) as f:
        y,trace = f["y"],f["trace"]
        if (str(f["side"])!=side or y.shape!=(300,b.N[side]) or y.dtype!=np.complex64 or
                trace.shape!=(300,b.N[side]//64,len(FIELDS)) or
                not np.isfinite(y).all() or not np.isfinite(trace).all()):
            raise ValueError("Wrong held source data")
    return torch.from_numpy(y),torch.from_numpy(trace)


@torch.inference_mode()
def diagnose(root, *, quality=False):
    fields=(11,12,14,15) if quality else tuple(range(len(FIELDS)))
    read_model=read_continuation if quality else read_net
    with (root/"held-fields.csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["side","stage","field","trained_on_field","r2","mae_scaled","blocks"])
        for side in b.SIDES:
            y,trace=held(root,side)
            true=scaled_targets(trace)[...,list(fields)].flatten(0,1).double()
            centered=(true-true.mean(0)).square().sum(0)
            for i in range(2,8):
                key=("O" if quality else "Z")+str(i)
                net=read_model(root,side,key).cuda()
                pred=torch.cat([net.training_parts(batch.cuda())[-1].cpu() for batch in y.split(8)])
                diff=pred.flatten(0,1).double()-true
                if not diff.isfinite().all():
                    raise ValueError("Nonfinite state prediction")
                for j,index in enumerate(fields):
                    field=FIELDS[index]
                    r2=(1-diff[:,j].square().sum()/centered[j]).item() if centered[j]>1e-12 else None
                    writer.writerow([side,key,field,int(i>=4 or (not quality and i==3 and index in [11,12])),
                                     r2,float(diff[:,j].abs().mean()),len(diff)])
                print("STATES",side,key,len(diff),flush=True)


def read_continuation(root,side,key):
    from observable_run import Observable, WISIG_PARENT, STEPS, SEED
    from many import RUN as N5_RUN
    folder=root/side/key
    cfg=b.read(folder/"frozen.json")
    source=b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side
    parent=b.RUNS/WISIG_PARENT/side/"Z0" if side=="wisig" else b.RUNS/N5_RUN/side/"N5"
    fields=("side","stage","source","parent","seed","steps","base_steps","reader_seed",
            "teacher","target_reads","U_label_reads")
    if tuple(cfg[k] for k in fields)!=(side,key,source.as_posix(),parent.as_posix(),SEED,
            STEPS[side],6000+LONG_STEPS[side],2026092701 if side=="wisig" else 2026092702,True,0,0):
        raise ValueError("Mismatched continuation")
    return load(folder/"final.pt",Observable(key)).eval().requires_grad_(False)


def export(root,base_bundle=None,*,actions=False,anchors=False,joint=False):
    dest=root/("Actions" if actions or anchors else "Study" if base_bundle else "LongIQ")
    if joint:
        dest=root/"Joint"
    (dest/"models").mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__).with_name("restore_long.py"),dest/"restore.py")
    versions=("N5","Q6")
    if base_bundle:
        for version in versions:
            for side in b.SIDES:
                for device in ("cpu","cuda"):
                    name=f"{version}-{side}-{device}.pt"
                    shutil.copyfile(base_bundle/"models"/name,dest/"models"/name)
        versions=tuple(f"O{i}" for i in range(8))
    constructor=read_continuation if base_bundle else read_net
    if actions or anchors:
        from gain_probe import read_action as constructor
        from panel import ANCHOR_ARMS, ACTION_ARMS
        versions=ANCHOR_ARMS if anchors else ACTION_ARMS
    if joint:
        from action_n5 import ActionN5
        from action_seeds_run import SEEDS
        from observable_run import WISIG_PARENT, STEPS
        from many import RUN as LORA_PARENT
        versions=tuple(a+d for a in ("AF8","AF9") for d in "ABC")
        def constructor(root,side,key):
            parent=b.RUNS/WISIG_PARENT/side/"Z0" if side=="wisig" else b.RUNS/LORA_PARENT/side/"N5"
            src=b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side
            folder=root/side/key
            m=b.read(folder/"frozen.json")
            fields=("side","stage","source","parent","seed","steps","reader_seed","target_reads",
                    "U_label_reads","f_updated","student_to_g")
            if tuple(m[f] for f in fields)!=(side,key,src.as_posix(),parent.as_posix(),SEEDS[key[-1]],
                    STEPS[side],2026092701 if side=="wisig" else 2026092702,0,0,True,key.startswith("AF9")):
                raise ValueError("Joint control mismatch")
            return load(folder/"final.pt",ActionN5("AF0")).eval().requires_grad_(False)
    checks=[]
    for side in b.SIDES:
        y,_=held(root,side)
        inputs=y.view(6,50,-1)[:,:3].reshape(-1,b.N[side])
        for version in versions:
            key="Z0" if side=="wisig" and version=="N5" else version
            for dev in ("cpu","cuda"):
                net=constructor(root,side,key).to(dev)
                example=inputs[:1].to(dev)
                traced=torch.jit.freeze(torch.jit.trace(net,example,check_trace=False))
                file=dest/"models"/f"{version}-{side}-{dev}.pt"
                tags=dict(side=side,length=str(b.N[side]),stage=version,backend=dev)
                traced.save(str(file),_extra_files=tags)
                loaded=torch.jit.load(str(file),map_location=dev).eval()
                errors=[]
                with torch.inference_mode():
                    for v in inputs.split(1):
                        packet=v.to(dev)
                        ref=net(packet)
                        out=loaded(packet)
                        torch.testing.assert_close(out,ref,atol=2e-5,rtol=1e-4)
                        errors.append(float((ref-out).abs().max()))
                    np.save(root/f"{version}-{side}-{dev}-expected.npy",net(example)[0].cpu().numpy())
                    for _ in range(8):
                        loaded(example)
                    delay=[]
                    for v in inputs.to(dev).split(1):
                        if dev=="cuda":
                            torch.cuda.synchronize()
                        t=time.perf_counter()
                        loaded(v)
                        if dev=="cuda":
                            torch.cuda.synchronize()
                        delay.append(1000*(time.perf_counter()-t))
                row=dict(side=side,version=version,stage=key,device=dev,n=len(errors),max_abs=max(errors),
                         bytes=file.stat().st_size,median_ms=float(np.median(delay)),
                         p95_ms=float(np.percentile(delay,95)))
                checks.append(row)
                print("EXPORT",json.dumps(row),flush=True)
        np.save(root/(side+"-received.npy"),inputs[0].numpy())
    b.save(root/"export-checks.json",dict(torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),cpu_threads=torch.get_num_threads(),checks=checks))


if __name__=="__main__":
    policy()
    if sys.argv[1]=="diagnose":
        diagnose(Path(sys.argv[2]))
    elif sys.argv[1]=="export":
        export(Path(sys.argv[2]))
    elif sys.argv[1]=="quality":
        diagnose(Path(sys.argv[2]),quality=True)
    elif sys.argv[1]=="joint":
        export(Path(sys.argv[2]),joint=True)
    elif sys.argv[1]=="anchors":
        export(Path(sys.argv[2]),Path(sys.argv[3]),anchors=True)
    elif sys.argv[1]=="actions":
        export(Path(sys.argv[2]),Path(sys.argv[3]),actions=True)
    elif sys.argv[1]=="study":
        export(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        raise ValueError("Use diagnose, quality, export or study")
