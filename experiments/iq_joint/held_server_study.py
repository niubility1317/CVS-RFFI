"""Frozen, source-only noise interventions on N607. No target data or labels."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def run(side,group):
    import torch
    import numpy as np
    from torch.nn import functional as F
    import bindings as b
    from export_unified_g import native_model
    from fit import policy
    from frozen_guide_run import FrozenStudy
    from fingerprint_preserve import FrozenReadout
    from iq_inverse import power
    policy()
    if side=="wisig":
        import rx_run
        rx_run.bind()
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    keys=list(cfg["versions"])[group::4]
    root=b.source_parent(side)/"R0"
    def model(k):
        return native_model(side,k,b.RUNS/cfg["versions"][k]).eval().requires_grad_(False).cuda()
    def rms(z):
        return power(z).mean(1,True).sqrt().clamp_min(1.e-8)
    def batches(q):
        return q.split(24)
    def restore(net,w):
        return torch.cat([net(a.cuda()).cpu() for a in batches(w)])
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    def encode(w):
        saved=[]
        for y in batches(w):
            logits,h,f,_,_=reader(exact(y.cuda()))
            # Average segmentwise similarity after encoding, retaining original segment positions.
            saved.append((logits.argmax(1).cpu(),F.normalize(h,dim=1).cpu(),F.normalize(f[:,:,1:6],dim=3).cpu()))
        return tuple(map(torch.cat,zip(*saved)))
    with torch.no_grad():
        x=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
        x=(x/rms(x)).cpu()
        if len(x)!=300:
            raise ValueError("Unexpected held count")
        mats=[np.load(root/(v+".npy"),allow_pickle=False,mmap_mode="r") for v in b.VIEWS[1:]]
        y,s=[torch.cat([b.tensor(m[:,j]).cpu() for m in mats]) for j in (0,1)]
        n=y-s
        eps=torch.randn(n.shape,dtype=n.dtype,generator=torch.Generator().manual_seed(2026122301))
        across=n.roll(300,0)
        obs=dict(clean=x,channel=s,half=s+.5*n,observed=y,
                 independent=s+rms(n)*eps/rms(eps),cross_scene=s+rms(n)*across/rms(across))
        label,teacher,parts=encode(x)
        start=time.monotonic()
        anchor=model("TC1")
        sources={}
        for name,w in obs.items():
            base=restore(anchor,w)
            baseline=encode(w)[0]
            sources[name]=base,baseline
        print("FROZEN_SOURCE_READY",side,group,len(y),flush=True)
        for key in keys:
            file=folder/(side+"-"+key+".json")
            if file.exists():
                continue
            net=model(key)
            records={}
            for name,w in obs.items():
                base,direct=sources[name]
                z=base if key=="TC1" else restore(net,w)
                if not z.isfinite().all():
                    raise FloatingPointError("Non-finite single waveform")
                pred,h,f=encode(z)
                multi=1 if name=="clean" else 6
                lab=label.repeat(multi)
                ok=pred==lab
                raw=direct==lab
                cs=(h*teacher.repeat(multi,1)).sum(1)
                feat=(f*parts.repeat(multi,1,1,1)).sum(3)
                ratio=(rms(z-base)/rms(base)).flatten()
                if name=="observed":
                    original=(z,h,pred)
                stats={}
                for scope,span in [("all",slice(None))]+([] if multi==1 else [
                        (v,slice(i*300,(i+1)*300)) for i,v in enumerate(b.VIEWS[1:])]):
                    u=ratio[span]
                    item=dict(n=len(u),direct=int(raw[span].sum()),restored=int(ok[span].sum()),
                              lost=int((raw&~ok)[span].sum()),found=int((~raw&ok)[span].sum()),
                              cosine=float(cs[span].mean()),branches=feat[span].mean(0).tolist(),
                              relative_anchor_median=100*float(u.median()),
                              relative_anchor_p95=100*float(torch.quantile(u,.95)),
                              relative_anchor_above_012=int((u>.012).sum()))
                    if name in ("independent","cross_scene"):
                        oz,oh,choice=original
                        item.update(same_choice=int((choice==pred)[span].sum()),
                                    cross_cosine=float((oh*h)[span].sum(1).mean()),
                                    noise_response=float((rms(z-oz)/rms(w-y))[span].median()))
                    stats[scope]=item
                records[name]=stats
            payload=dict(side=side,arm=key,labels_used=False,target_reads=0,conditions=records)
            with file.with_suffix(".tmp").open("x") as out:
                json.dump(payload,out,allow_nan=False)
            file.with_suffix(".tmp").rename(file)
            print("HELD_DOSES",side,key,round(time.monotonic()-start,2),flush=True)
            del net
    reader.close()
    guard.end_reader(ref)


def launch():
    from dispatch import available
    pending=[(s,i) for i in range(4) for s in ("wisig","lora")]
    running={}
    start=time.monotonic()
    failure=[]
    while pending or running:
        for k,(p,g) in list(running.items()):
            if p.poll() is not None:
                del running[k]
                if p.returncode!=0:
                    failure.append(k)
        if failure and not running:
            raise RuntimeError(failure)
        if pending and not failure:
            taken={v[1] for v in running.values()}
            for gpu in available(7800):
                if not pending:break
                if gpu in taken:continue
                side,idx=pending[0]
                keys=list(cfg["versions"])[idx::4]
                if not all((Path(cfg["runs"])/cfg["versions"][k]/side/k/"complete.json").exists()
                           for k in keys):
                    break
                pending.pop(0)
                key=side+str(idx)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS="2",
                         OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
                with (folder/(key+".log")).open("xb") as log:
                    p=subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),side,str(idx)],
                                       cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                running[key]=(p,gpu)
                print("START",key,p.pid,gpu,flush=True)
        if (pending or running) and time.monotonic()-start>6*3600:
            raise TimeoutError("Missing completed checkpoint or available device")
        if pending or running:time.sleep(60)
    out=[]
    for side in ("wisig","lora"):
        for key in cfg["versions"]:
            q=json.loads((folder/(side+"-"+key+".json")).read_text())
            if (q['side'],q['arm'],q['labels_used'],q['target_reads'])!=(side,key,False,0):
                raise ValueError("Mismatched source summary")
            out.append(q)
    with (folder/"source-only.json").open("x") as f:
        json.dump(out,f)
    print("HELD_COMPLETE",len(out),flush=True)


if __name__=="__main__":
    folder=Path(__file__).resolve().parent
    cfg=json.loads((folder/"jobs.json").read_text())
    sys.path.insert(0,cfg["release"])
    if len(sys.argv)==1:
        launch()
    else:
        run(sys.argv[1],int(sys.argv[2]))
