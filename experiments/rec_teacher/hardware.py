"""Fixed-channel finite differences for four L packets. Builder only, never deployed."""
import os
import sys
import json
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np

from common import BASE, SIDE, N, BATCHES, source, validate_bank, check, save

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/"code")]
from experiments import pagr_teacher_precompute as pc
from leo_practical.channel import (ChannelStream, normalize_input, fractional_delay_kernel,
                                   receiver_for_session)
from experiments.wisig_crop24.tail import ResidualChannel


def coefficients(side,x,cfg,key):
    channel,session,noise = map(int,key)
    rx = receiver_for_session(cfg,session,"source_replay")
    if side=="wisig":
        link = ResidualChannel(cfg,channel,rx)
        link.latent.rngs["noise"] = np.random.default_rng(noise)
        y,m,t = link.process(x,return_traces=True)
        h = t["residual_kernel"]
        check(cfg.boundary=="reflect" and len(h)<=256,"WiSig FIR layout")
        kernels = np.pad(h,(0,256-len(h)))[None]
        taps = np.ones((1,len(y)),np.complex128)
    else:
        link = ChannelStream(cfg,channel,rx)
        link.rngs["noise"] = np.random.default_rng(noise)
        y,m,t = link.process(np.pad(x,(0,24)),preceding_context=np.zeros(128,complex),
                             return_traces=True,return_operator=True)
        kernels = np.zeros((9,96),np.complex128)
        taps = np.zeros((9,len(y)),np.complex128)
        for s,delays in enumerate(m["delays_samples_by_state"]):
            for j,lag in enumerate(delays):
                k = int(lag)
                check(0<=k<=47,"LoRa FIR width")
                kernels[3*s+j,k:k+49] = fractional_delay_kernel(lag-k,24)
                taps[3*s+j] = t["coefficients"][:,j]*t["path_gain"]*(t["state"]==s)
    check(m["numerical_filter_latency_samples"]==24 and not m["channel_equalization_applied"],
          "wrong simulator")
    main = t["operator_main"][24:]
    mirror = t["operator_image"][24:]/main.conj()
    gain = 10**(m["agc_gain_db"]/20)
    return (y[24:],t["pre_agc_signal"][24:]*gain,kernels,taps[:,24:]*main*gain,mirror)


def apply(x,kernels,taps,mirror):
    u = np.pad(x,(0,24))
    if len(kernels)==1:
        u = np.pad(u,(kernels.shape[1]-1,0),mode="reflect")
    else:
        u = np.pad(u,(kernels.shape[1]-1,0))
    z = sum(np.convolve(u,h,"valid")[24:]*a for h,a in zip(kernels,taps) if np.any(a))
    return z+mirror*z.conj()


def hardware(x,kind,eps):
    if kind==0:
        d = (np.abs(x)**2-1)*x*(.55+.84j)
    elif kind==1:
        d = x.conj()*(.8-.6j)
    else:
        d = np.r_[0j,x[:-1]]*(.3+.95j)
    # Remove scale and common phase from each local hardware direction.
    d = d-x*np.vdot(x,d)/np.vdot(x,x)
    d = d/max(np.mean(abs(d)**2)**.5,1e-7)
    z = np.stack([x+eps*d,x-eps*d])
    return z/np.sqrt(np.mean(abs(z)**2,axis=1,keepdims=True))


def row(job):
    visit,start = job
    plan = PLANS[visit]
    out = BASE/"pairs"/f"v{visit}"/f"b{start:04d}"
    out.mkdir()
    ref = np.load(SRC/f"v{visit}"/out.name/"received.npy",mmap_mode="r")
    values = []
    worst = 0.
    held = []
    for b in range(len(ref)):
        j = start+b
        ids = plan["ids"][j]
        coords = np.argwhere(ids < 4*BATCHES[SIDE])
        check(len(coords)==4,"L rectangle")
        for k,(g,a) in enumerate(coords):
            index = j,g,a,1
            x = normalize_input(CLEAN[ids[g,a]].astype(np.complex128))[0]
            key = [plan[name][index] for name in ("channel","session","noise")]
            y,quiet,h,c,r = coefficients(SIDE,x,CFGS[plan["scene"][index]],key)
            check(np.allclose(y,ref[b,g,a,1],atol=2e-6,rtol=0),"mismatched anchor")
            err = np.linalg.norm(apply(x,h,c,r)-quiet)/max(1e-12,np.linalg.norm(quiet))
            check(err<1e-7,"operator mismatch")
            worst = max(err,worst)
            kind = (k+j+visit)%2
            eps = (.012,.025)[(j+visit+k//2)%2]
            def pair(kind,eps):
                clean = hardware(x,kind,eps)
                obs = np.stack([y+apply(z-x,h,c,r) for z in clean])
                return np.concatenate([clean,obs])
            values.append((pair(kind,eps),h,c,r,quiet))
            if visit==0 and j<64:
                held.append(pair(2,.018))
    for name,data in zip(("pair","kernel","taps","image","quiet"),zip(*values)):
        block = np.asarray(data,dtype=np.complex64)
        check(np.isfinite(block).all(),"nonfinite hardware pair")
        with (out/(name+".npy")).open("xb") as f:
            np.save(f,block.reshape(len(ref),4,*block.shape[1:]),allow_pickle=False)
    if held:
        with (out/"held.npy").open("xb") as f:
            np.save(f,np.asarray(held,dtype=np.complex64),allow_pickle=False)
    return len(values),worst


def build():
    global CLEAN,PLANS,CFGS,SRC
    os.nice(10)
    begin = time.monotonic()
    SRC = source(SIDE,"REL")
    validate_bank(SIDE,"REL",SRC)
    d = BASE/"pairs"
    d.mkdir()
    CFGS = pc.configs(SIDE)
    CLEAN = np.load(SRC/"clean.npy",mmap_mode="r")
    PLANS, jobs = [],[]
    for visit in range(6):
        (d/f"v{visit}").mkdir()
        with np.load(SRC/f"v{visit}/plan.npz",allow_pickle=False) as f:
            PLANS.append(dict(f))
        jobs.extend((visit,start) for start in range(0,BATCHES[SIDE],5))
    count = 0
    worst = 0.
    with mp.get_context("fork").Pool(12 if SIDE=="wisig" else 24) as pool:
        for i,(n,err) in enumerate(pool.imap_unordered(row,jobs),1):
            count += n
            worst = max(err,worst)
            if i==1 or i%50==0:
                print("PAIRS",SIDE,i,len(jobs),count,worst,round(time.monotonic()-begin,2),flush=True)
    check(count==BATCHES[SIDE]*24,"incomplete source pairs")
    save(d/"complete.json",dict(side=SIDE,source=str(SRC),observations=2*count,anchors=count,held=256,
          cycle=2,role="L_s",max_relative_error=worst,seconds=time.monotonic()-begin))
