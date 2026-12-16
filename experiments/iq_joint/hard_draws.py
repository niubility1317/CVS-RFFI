"""Independent hard-channel realizations, matched within source receiver and role."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
import bindings as b
import pairs
from physical_traces import BLOCK, FIELDS, summarize
from rx_bank import physical_groups
from action_n5 import ActionN5
from fit import load
from refine_run import training_bank
from observable_run import joint, WISIG_PARENT

RUN="20261216-phase1-iq-hard-draws-wisig-lora-m2-r45"
KEY=2026121701
SCENES=(b.VIEWS[3],)*2+(b.VIEWS[6],)*4


def draw_key(a,mate,slot):
    return f"hard-{KEY}-{min(a,mate)}-{slot}"


def render(span):
    lo,hi=span
    n=b.N[domain]
    obs=np.empty((hi-lo,len(SCENES),2,n),np.complex64)
    tags=np.empty((hi-lo,len(SCENES),n//BLOCK,len(FIELDS)),np.float32)
    for j in range(lo,hi):
        for k,scene in enumerate(SCENES):
            key=draw_key(j,mates[j],k)
            y,s,window,meta,t=pairs.render(domain,packets[j],key,groups[j],scene,trace_only=True)
            obs[j-lo,k]=y,s
            tags[j-lo,k]=summarize(window,meta,t)
    if not np.isfinite(obs).all() or not np.isfinite(tags).all():
        raise FloatingPointError("Nonfinite hard draw")
    return lo,hi,obs,tags


def metadata(side,src,n):
    return dict(side=side,source=str(src),n=n,block=BLOCK,fields=list(FIELDS),scenes=list(SCENES),
                simulator_seed=b.SEED,draw_seed=KEY,observations=n*len(SCENES),
                U_label_reads=0,target_reads=0)


def read_hard(side,src,n):
    folder=b.RUNS/RUN/side
    cfg=b.read(folder/"complete.json")
    if any(cfg[k]!=v for k,v in metadata(side,src,n).items()):
        raise ValueError("Hard observation contract mismatch")
    iq,tags=(np.load(folder/(k+".npy"),allow_pickle=False,mmap_mode="r") for k in ("draws","trace"))
    if (iq.shape!=(n,6,2,b.N[side]) or iq.dtype!=np.complex64 or
            tags.shape!=(n,6,b.N[side]//64,16) or tags.dtype!=np.float32):
        raise ValueError("Hard observation dimensions")
    return iq,tags


def prepare(side):
    global domain,packets,groups,mates
    if side not in b.SIDES:
        raise ValueError(side)
    domain=side
    if side=="wisig":
        import rx_run
        rx_run.bind()
        joint.N5_RUN=WISIG_PARENT
    src,origin=joint.origin(side)
    base=training_bank(side,src)
    out=b.RUNS/RUN/side
    out.mkdir()
    xl,rl,_=b.roles(side,"L_s")
    xu,ru,_=b.roles(side,"U_s")
    keep=np.setdiff1d(np.arange(len(xu)),b.held_ids(side))
    packets=np.concatenate([xl,xu[keep]])
    groups=np.concatenate([rl,ru[keep]])
    mates,_=physical_groups(groups,len(xl))
    if not np.array_equal(mates,np.load(src/"mate.npy",allow_pickle=False)) or len(base)!=len(packets):
        raise ValueError("Incompatible source layout")
    for i in (0,len(xl),len(base)-1):
        x=packets[i]
        np.testing.assert_allclose(base[i,0],x/np.sqrt(np.mean(abs(x)**2)),rtol=1e-5,atol=2e-6)
    with torch.no_grad():
        net=load(origin/"final.pt",ActionN5("AF0")).eval()
        y=torch.frombuffer(bytearray(base[:2,1].tobytes()),dtype=torch.complex64).reshape(2,-1)
        if not net(y).isfinite().all():
            raise ValueError("Invalid same-side parent")
    pairs.api=b.sim_imports()
    _,_,example,labels=render((0,1))
    for i,v in ((11,example[:,:,1]),(12,example[:,:,0]-example[:,:,1])):
        np.testing.assert_allclose(labels[...,i],(abs(v.reshape(1,6,-1,64))**2).mean(-1),
                                   rtol=3e-5,atol=3e-6)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    n=len(base)
    signals=np.lib.format.open_memmap(out/"draws.npy",mode="w+",dtype=np.complex64,shape=(n,6,2,b.N[side]))
    trace=np.lib.format.open_memmap(out/"trace.npy",mode="w+",dtype=np.float32,
                                   shape=(n,6,b.N[side]//BLOCK,len(FIELDS)))
    spans=[(i,min(i+12,n)) for i in range(0,n,12)]
    start=time.monotonic()
    means=np.zeros((6,3),np.float64)
    with ProcessPoolExecutor(max_workers=12 if side=="lora" else 8,
                             mp_context=get_context("fork")) as pool:
        for lo,hi,values,tags in pool.map(render,spans):
            signals[lo:hi]=values
            trace[lo:hi]=tags
            means+=tags[...,[11,12,15]].mean(2,dtype=np.float64).sum(0)
            if hi in (12,120) or hi%2400==0 or hi==n:
                print("HARD",side,hi,n,round(time.monotonic()-start,1),flush=True)
    signals.flush()
    trace.flush()
    b.save(out/"complete.json",dict(**metadata(side,src,n),mean_power_noise_blocked=(means/n).tolist(),
                                     seconds=time.monotonic()-start))


def launch():
    root=b.RUNS/RUN
    root.mkdir()
    procs={}
    for side in b.SIDES:
        with (root/(side+".log")).open("xb") as log:
            procs[side]=subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),side],
                         stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    b.save(root/"pids.json",{side:proc.pid for side,proc in procs.items()})
    status={side:proc.wait() for side,proc in procs.items()}
    if any(status.values()):
        raise RuntimeError(status)
    b.save(root/"remote_complete.json",{s:b.read(root/s/"complete.json") for s in b.SIDES})


if __name__=="__main__":
    torch.set_num_threads(1)
    if len(sys.argv)==1:
        launch()
    else:
        prepare(sys.argv[1])
