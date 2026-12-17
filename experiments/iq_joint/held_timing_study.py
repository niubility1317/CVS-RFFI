"""Source-only timing stress test of a previously frozen coordinate model."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def shift(u,lag,wrap):
    if wrap:
        return u.roll(lag,dims=1)
    from iq_inverse import delay
    return delay(u,lag)


def study(side):
    import numpy as np
    import torch
    import bindings as b
    from coordinate_fusion import orientation,blend,contributions
    from export_unified_g import native_model
    from fit import policy
    from frozen_guide_run import FrozenStudy
    from iq_inverse import power
    from predict import decide
    from coordinate_fusion_run import RUN
    policy()
    if side=="wisig":
        import rx_run
        rx_run.bind()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    src=b.source_parent(side)/"R0"
    model=native_model(side,"CFX5",b.RUNS/RUN).eval().requires_grad_(False).cuda()
    output={}
    def reader(a):
        return decide(ref,exact(a),side)
    with torch.no_grad():
        clean=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
        clean=clean/power(clean).mean(1,True).sqrt()
        if len(clean)!=300:
            raise ValueError("Unexpected held panel")
        label=torch.cat([reader(part) for part in clean.split(24)])
        for view in b.VIEWS[1:]:
            data=np.load(src/(view+".npy"),allow_pickle=False,mmap_mode="r")
            observed=b.tensor(data[:,0])
            noiseless=b.tensor(data[:,1])
            output[view]={}
            cases=(("native",0,False),("early_zero",-24,False),("late_zero",24,False),
                   ("early_wrap",-24,True),("late_wrap",24,True))
            for name,lag,wrap in cases:
                pieces=[]
                y=shift(observed,lag,wrap)
                s=shift(noiseless,lag,wrap)
                torch.testing.assert_close(y-s,shift(observed-noiseless,lag,wrap),atol=1.e-6,rtol=1.e-5)
                if wrap:
                    torch.testing.assert_close(power(y).mean(1),power(observed).mean(1))
                for start in range(0,len(clean),24):
                    sl=slice(start,start+24)
                    a,b0,d,p,q=model.components(y[sl])
                    applied_s,applied_d=contributions("CFX5",b0,d,p,q)
                    oracle=orientation(y[sl],clean[sl])[0][:,0]
                    signal=orientation(s[sl],clean[sl])[0][:,0]
                    z=blend("CFX5",a,b0,d,p,q)
                    if name=="native" and start==0:
                        torch.testing.assert_close(model(y[sl]),z,rtol=0,atol=0)
                    answers=[(reader(w)==label[sl]).float() for w in (y[sl],a,a+b0,a+d,z)]
                    def size(t):
                        return (power(t).sum(1)/power(a).sum(1).clamp_min(1.e-8)).sqrt()
                    u,v=size(applied_s),size(applied_d)
                    both=(u>1.e-6)&(v>1.e-6)
                    balanced=both&(9*torch.minimum(u,v)>=torch.maximum(u,v))
                    measures=[p[:,0],q.mean(1),oracle,signal,(p[:,0]>=.5).float(),(oracle>=.5).float(),
                              ((p[:,0]>=.5)==(oracle>=.5)).float(),both.float(),balanced.float(),*answers]
                    pieces.append(torch.stack(measures,1).cpu())
                values=torch.cat(pieces)
                if not values.isfinite().all():
                    raise FloatingPointError("Invalid timing statistic")
                output[view][name]=values
            print("TIMING",side,view,len(clean),flush=True)
    guard.end_reader(ref)
    metrics=["p","local_p","p_clean","p_signal","shift","clean_shift","same_as_clean_orientation",
             "both","balanced","direct","anchor","spectral","detail","combined"]
    rows=[]
    for scene in (*b.VIEWS[1:],"six"):
        group=[scene] if scene!="six" else list(b.VIEWS[1:])
        base=torch.cat([output[v]["native"] for v in group])
        for name,lag,wrap in cases:
            m=torch.cat([output[v][name] for v in group])
            t=dict(side=side,view=scene,condition=name,lag=lag,wrap=wrap,n=len(m))
            for j,k in enumerate(metrics):
                t[k]=float(m[:,j].mean()) if j<4 else int(m[:,j].sum())
            t["changed_route"]=int((m[:,4]!=base[:,4]).sum())
            t["changed_ref"]=int((m[:,5]!=base[:,5]).sum())
            rows.append(t)
    with (directory/(side+".json")).open("x") as f:
        json.dump(rows,f)
    print("COMPLETE",side,len(rows),flush=True)


def launch():
    from dispatch import available
    jobs={}
    waiting=["lora","wisig"]
    while waiting:
        used={gpu for job,gpu in jobs.values() if job.poll() is None}
        for gpu in available(7800):
            if gpu in used or not waiting:
                continue
            side=waiting.pop(0)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS="2",
                     MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
            with (directory/(side+".log")).open("xb") as log:
                job=subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),side],
                                     env=env,cwd=directory,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            jobs[side]=(job,gpu)
            print("START",side,job.pid,gpu,flush=True)
        if waiting:
            time.sleep(60)
    status={k:p.wait() for k,(p,_) in jobs.items()}
    if any(status.values()):
        raise RuntimeError(status)
    print("FINISHED",status,flush=True)


if __name__=="__main__":
    directory=Path(__file__).resolve().parent
    sys.path.insert(0,(directory/"release.txt").read_text().strip())
    if len(sys.argv)==1:
        launch()
    else:
        study(sys.argv[1])
