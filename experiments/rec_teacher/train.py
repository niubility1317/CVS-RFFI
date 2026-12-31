import sys
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque

import numpy as np
import torch

from common import REFIT, FAST_LORA, PERIODIC, MODAL, PROJECT, BATCHES, N, K, RUN, check, source, validate_bank


def tensor(a):
    # Torch 2.1 on N607 has no working NumPy 2.x bridge.
    a = np.ascontiguousarray(a)
    dtype = {"complex64":torch.complex64,"int64":torch.int64,"float32":torch.float32}[a.dtype.name]
    return torch.frombuffer(bytearray(a.tobytes()),dtype=dtype).view(a.shape)


def checked(side, y, t):
    n = N[side]
    perm = t["permutation"]
    tx = t["tx"].astype(np.int64).reshape(40)
    ids = t["ids"].ravel()
    mask = ids < 4*BATCHES[side]
    rx_values = np.array([1,3,4,6,8] if side == "wisig" else [0,1,2,3,4])
    rx = np.searchsorted(rx_values,t["rx_i"].ravel()).astype(np.int64)
    check(y.shape == (120,n) and t["clean"].shape == (10,4,n)
          and np.array_equal(np.sort(perm),np.arange(120)) and len(np.unique(ids)) == 40
          and mask.sum() == 4 and np.all(tx[~mask] == -1)
          and np.all((tx[mask] >= 0) & (tx[mask] < K[side]))
          and np.array_equal(rx_values[rx], t["rx_i"].ravel())
          and len(np.unique(tx[mask])) == 2 and len(np.unique(rx[mask])) == 2
          and len(set(zip(tx[mask],rx[mask]))) == 4, "bad IQ/role/rectangle")
    if MODAL:
        check((mask.reshape(10,4).sum(1)==4).sum()==1,"split L rectangle")
    return [tensor(a) for a in (y,t["clean"].reshape(40,n),np.argsort(perm).astype(np.int64),
                                 tx,rx,t["physics"].reshape(40,3,-1))]


def batches(side, arm, visit, offset=0):
    bank = source(side,arm)
    validate_bank(side,arm,bank)
    release = str(PROJECT/"releases"/(RUN+"-release"))
    if release not in sys.path:
        sys.path.insert(0,release)
    from experiments.pagr_teacher_precompute import batches as retrieve
    return retrieve(bank,visit,offset)


def pair_info(t):
    extra=t["extra"].astype(np.int64).reshape(40)
    which=t["parent"].astype(np.int64).reshape(40)
    use=extra==0
    check(np.all((which[use]>=0)&(which[use]<2)),"missing noise parent")
    for name in ("channel","session","noise"):
        a=t[name].reshape(40,3)[use]
        match=a[:,2]==a[np.arange(len(a)),which[use]]
        check(np.all(match==(name!="noise")),"incorrect paired "+name)
    return [tensor(extra),tensor(which)]


def stream(side, arm, visit, offset):
    iterator = batches(side,arm,visit,offset)
    def fetch(j):
        start = time.perf_counter()
        y,t = next(iterator)
        data = [a.pin_memory() for a in checked(side,y,t)]
        if PERIODIC or REFIT:
            data.extend(pair_info(t))
        if MODAL:
            data.append(tensor(t["scene"][:,0,0].astype(np.int64)))
        return data, time.perf_counter()-start
    with ThreadPoolExecutor(1) as pool:
        pending = deque()
        for j in range(offset, BATCHES[side]):
            while len(pending) < min(3,BATCHES[side]-j):
                pending.append(pool.submit(fetch,j+len(pending)))
            start = time.perf_counter()
            data, decode = pending.popleft().result()
            yield j, data, decode, time.perf_counter()-start


def guidance(api, side):
    ref, exact, projector = api.b.get_reader(side)
    if FAST_LORA:
        from lora_fast import FrontEnd
        exact=FrontEnd(exact)
    ref.eval().requires_grad_(False)
    def project(x):
        return api.b.forward(ref,projector(x),side)
    def evaluate(x):
        return api.b.forward(ref,exact(x),side)
    project.params=sum(p.numel() for p in ref.parameters())
    return project,evaluate
