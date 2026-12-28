"""Read a single side's aligned training role. No V or query in prior estimation."""
import os
import sys
from types import SimpleNamespace

import numpy as np

from common import BASE, BANK, PROJECT, RUN, SIDE, N, BATCHES, source, validate_bank, check


def next_cycle():
    os.nice(12)
    release = PROJECT/"releases"/(BANK+"-release")
    sys.path[:0] = [str(PROJECT/"releases"/(RUN+"-release")),str(release),str(release/"code")]
    from experiments import pagr_teacher_precompute as pc
    args = SimpleNamespace(project=PROJECT, seed=2026122809, cycle=2,
                           tail_dir=PROJECT/"releases/20261228-phase1-wisig-crop24-cde-m3-r01-release",
                           workers=12 if SIDE=="wisig" else 40)
    (BASE/"cycle2").mkdir()
    pc.prepare(SIDE,args,BASE/"cycle2"/SIDE)


def source_prior():
    import torch
    from train import tensor
    d = source(SIDE,"BASE")
    validate_bank(SIDE,"BASE",d)
    packets = np.load(d/"clean.npy",mmap_mode="r",allow_pickle=False)
    check(packets.shape==(BATCHES[SIDE]*40,N[SIDE]) and packets.dtype==np.complex64,"bad source IQ")
    width = 256 if SIDE=="wisig" else 1024
    # Aggregate all source packets. LoRa uses its first chirp and a coherent central average.
    gram = np.zeros((width,width),np.complex128)
    num = 0
    for j in range(0,len(packets),512):
        a = packets[j:j+512].astype(np.complex128)
        if SIDE=="lora":
            z = a.reshape(len(a),8,width)
            angle = np.angle((z*z[:,:1].conj()).mean(-1,keepdims=True))
            a = np.concatenate([z[:,0],(z*np.exp(-1j*angle))[:,1:7].mean(1)])
        a /= np.sqrt(np.mean(abs(a)**2,1,keepdims=True))
        gram += a.conj().T@a
        num += len(a)
    vals, vecs = np.linalg.eigh(gram/num)
    vecs = vecs[:,::-1][:,:128]
    # Fix the arbitrary phase of each eigenvector deterministically.
    phase = np.angle(vecs[np.abs(vecs).argmax(0),np.arange(128)])
    vecs = vecs*np.exp(-1j*phase[None,:])
    check(np.isfinite(vals).all() and abs(vals.sum()/width-1)<1e-6,"bad source covariance")
    payload = dict(side=SIDE,cycle=1,n=len(packets),basis=tensor(vecs.astype(np.complex64)),
                   power=tensor(vals[::-1][:128].astype(np.float32)))
    with (BASE/SIDE/"prior.pt").open("xb") as file:
        torch.save(payload,file)
    print("SOURCE_PRIOR",SIDE,len(packets),float(vals[-128:].sum()/width),flush=True)
