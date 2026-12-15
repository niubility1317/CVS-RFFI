"""Replay the existing 12 source draws; align privileged labels to the received frame."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys
import subprocess
from pathlib import Path
import numpy as np
import torch
import bindings as b
import pairs
import many
from many_render import original_layout, scene_order
from refine_run import parent, training_bank
from fit import load
from measurement import NativeMeasurement

RUN = "20261215-phase1-iq-physical-traces-wisig-lora-m2-r30"
BLOCK = 64
FIELDS = ("h0_real","h1_real","h2_real","h0_imag","h1_imag","h2_imag",
          "delay0","delay1","delay2","image_real","image_imag","signal_power",
          "noise_power","cycles_per_sample","agc_db","blocked_fraction")


def summarize(window,meta,t):
    """Mean time-varying coefficients, not a stationary inverse channel."""
    gain = 10.**(meta["agc_gain_db"]/20.)
    main = t["operator_main"][window]
    ratio = t["operator_image"][window]/main.conj()
    h = (gain*t["path_gain"][window]*main)[:,None]*t["coefficients"][window]
    state = t["state"][window]
    delays = np.asarray(meta["delays_samples_by_state"])[state]
    def avg(x):
        return x.reshape(-1,BLOCK,*x.shape[1:]).mean(1)
    c = avg(h)
    image = avg(ratio)
    signal = avg(abs(gain*t["pre_agc_signal"][window])**2)
    noise = avg(abs(gain*t["pre_agc_noise"][window])**2)
    return np.column_stack((c.real,c.imag,avg(delays),image.real,image.imag,signal,noise,
          np.full(len(c),meta["output_frequency_hz"]/meta["fs_hz"]),
          np.full(len(c),meta["agc_gain_db"]),avg(state==2))).astype(np.float32)


def trace_one(j,slot,kind):
    scene = scene_order(levels[j],slot,kind)
    index = min(j,mates[j])
    key = f"many-{many.SEED}-{index}-{slot}-{kind}" if slot else f"fit-{index}-{kind}"
    obs,signal,window,meta,t = pairs.render(side,packets[j],key,groups[j],scene,trace_only=True)
    ref = extra[j,slot-1,kind] if slot else base[j,1+2*kind:3+2*kind]
    err = max(float(np.max(abs(obs-ref[0]))),float(np.max(abs(signal-ref[1]))))
    if not np.isfinite(err) or err>2e-6:
        raise ValueError(f"Trace does not correspond to {side}/{j}/{slot}/{kind}: {err}")
    return summarize(window,meta,t),err


def block(span):
    lo,hi = span
    result = np.empty((hi-lo,6,2,b.N[side]//BLOCK,len(FIELDS)),np.float32)
    worst = 0.
    for j in range(lo,hi):
        for slot in range(6):
            for kind in range(2):
                result[j-lo,slot,kind],err = trace_one(j,slot,kind)
                worst = max(worst,err)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite target")
    return lo,hi,result,worst


def prepare(domain):
    global side,base,extra,packets,mates,levels,groups
    if domain not in b.SIDES:
        raise ValueError(domain)
    side = domain
    out = b.RUNS/RUN/side
    out.mkdir()
    src,s3 = parent(side)
    base = training_bank(side,src)
    extra = many.extra_bank(side,len(base))
    xl,rl,_ = b.roles(side,"L_s")
    xu,ru,_ = b.roles(side,"U_s")
    keep = np.setdiff1d(np.arange(len(xu)),b.held_ids(side))
    packets,groups = np.concatenate((xl,xu[keep])),np.concatenate((rl,ru[keep]))
    mates,levels = original_layout(groups,len(xl))
    if not np.array_equal(mates,np.load(src/"mate.npy",allow_pickle=False)):
        raise ValueError("Source pairing mismatch")
    with torch.no_grad():
        net = load(s3/"final.pt",NativeMeasurement("S3")).eval()
        test = torch.frombuffer(bytearray(base[:2,1].tobytes()),dtype=torch.complex64).reshape(2,-1)
        if not torch.isfinite(net(test)).all():
            raise ValueError("Invalid checkpoint")
    pairs.api = b.sim_imports()
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    shape = (len(base),6,2,b.N[side]//BLOCK,len(FIELDS))
    buf = np.lib.format.open_memmap(out/"trace.npy",mode="w+",dtype=np.float32,shape=shape)
    spans = [(i,min(i+16,len(base))) for i in range(0,len(base),16)]
    worst = 0.
    workers = 14 if side=="lora" else 8
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("fork")) as pool:
        for lo,hi,values,err in pool.map(block,spans):
            buf[lo:hi] = values
            worst = max(worst,err)
            if lo%2048==0 or hi==len(base):
                print("TRACE",side,hi,len(base),worst,flush=True)
    buf.flush()
    b.save(out/"complete.json",dict(side=side,shape=shape,fields=FIELDS,block=BLOCK,
        source=str(src),extension=str(b.RUNS/many.RUN/side),seed=b.SEED,extra_seed=many.SEED,
        observations=len(base)*12,max_abs_error=worst,target_reads=0,U_label_reads=0))


def launch():
    root = b.RUNS/RUN
    root.mkdir(exist_ok=False)
    jobs = {}
    for name in b.SIDES:
        with (root/(name+".log")).open("xb") as log:
            jobs[name] = subprocess.Popen([sys.executable,"-Bu",str(Path(__file__).resolve()),name],
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    b.save(root/"pids.json",{name:p.pid for name,p in jobs.items()})
    status = {name:p.wait() for name,p in jobs.items()}
    if any(status.values()):
        raise RuntimeError(status)
    b.save(root/"remote_complete.json",{s:b.read(root/s/"complete.json") for s in b.SIDES})


if __name__=="__main__":
    torch.set_num_threads(1)
    if len(sys.argv)==1:
        launch()
    else:
        prepare(sys.argv[1])
