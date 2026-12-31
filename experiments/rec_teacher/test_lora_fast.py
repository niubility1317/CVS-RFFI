"""CPU reproducibility for the archived E112 W24 path, without query or receiver recordings."""
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from lora_fast import checked_frontend, prepare_cpu


def test(archive,models):
    sys.path.insert(0,archive)
    from experiments.pamf_lora_main import wisig_w24_input as dsp
    def make(stats):
        w=SimpleNamespace(dsp=dsp)
        def original(p):
            return w.dsp.normalize(w.dsp.encode(w.dsp.aperture(p),"full"),stats)
        return original
    funcs=[]
    for seed in (2026092701,2026092702,2026092703):
        with np.load(Path(models)/str(seed)/"normalization.npz",allow_pickle=False) as d:
            funcs.append(make((d["median"],d["scale"])))
    fast=checked_frontend(tuple(funcs))
    try:
        checked_frontend((funcs[0],make((fast.stats[0]+.01,fast.stats[1]))))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a different calibration")
    rng=np.random.default_rng(1927)
    for n in (1,4,7,16,23,24,31,39,40,41,64,120,144,160,359,360):
        z=(rng.standard_normal((n,8192),dtype=np.float32)+1j*rng.standard_normal((n,8192),dtype=np.float32)).astype(np.complex64)
        expected=funcs[0](z)
        result=prepare_cpu(z,dsp,fast.stats)
        assert np.array_equal(expected,result),(n,np.abs(expected-result).max())
        if n in (40,360):
            t=time.perf_counter()
            for f in funcs:
                assert np.array_equal(expected,f(z))
            mid=time.perf_counter()
            assert np.array_equal(expected,prepare_cpu(z,dsp,fast.stats))
            end=time.perf_counter()
            print(n,"original_three_ms",round(1000*(mid-t),2),"shared_ms",round(1000*(end-mid),2))
    print("PASS 16 batch sizes / real frozen calibration / changed scale rejected")


if __name__=="__main__":
    test(*sys.argv[1:])
