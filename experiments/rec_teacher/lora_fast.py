"""Exact E112 preprocessing. Share only the calibrated input, never a prediction or a weight."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from inspect import getclosurevars
import time

import numpy as np
import torch


@lru_cache(maxsize=1)
def _workers():
    # Bounded per GPU worker; no subprocess pools or cross-run caches.
    return ThreadPoolExecutor(max_workers=4, thread_name_prefix="lora-aperture")


def prepare_cpu(packets, dsp, stats):
    if packets.dtype!=np.complex64 or packets.ndim!=2 or packets.shape[1]!=8192 or len(packets)==0:
        raise ValueError("expected nonempty native LoRa IQ")
    if len(packets)<24:
        aperture=dsp.aperture(packets)
    else:
        chunks=np.array_split(packets,4)
        aperture=np.concatenate(list(_workers().map(dsp.aperture,chunks)),axis=0)
    # Keep FFT, fine carrier, detail and normalization at the exact original batch shape.
    return dsp.normalize(dsp.encode(aperture,"full"),stats)


class FrontEnd:
    def __init__(self,encode):
        env=getclosurevars(encode).nonlocals
        self.w=env["w"]
        self.stats=env["stats"]
        self.code=encode.__code__
        if self.w.dsp.__name__!="experiments.pamf_lora_main.wisig_w24_input":
            raise ValueError("expected archived W24 DSP")

    def __call__(self,z):
        packets=np.from_dlpack(z.detach().contiguous().cpu())
        inputs=prepare_cpu(packets,self.w.dsp,self.stats)
        return self.w.tensor(inputs,"cuda:0")


@lru_cache(maxsize=1)
def checked_frontend(encoders):
    first=FrontEnd(encoders[0])
    for encode in encoders[1:]:
        other=FrontEnd(encode)
        if (first.code is not other.code or first.w.dsp is not other.w.dsp
            or len(first.stats)!=len(other.stats)
            or not all(a.dtype==b.dtype and np.array_equal(a,b) for a,b in zip(first.stats,other.stats))):
            raise ValueError("incompatible frozen E112 reader inputs")
    return first


def shared_decisions(api,models,z):
    encode=checked_frontend(tuple(m[2] for m in models))
    x=encode(z)
    return torch.stack([api.decide(model,x,"lora") for _,model,_ in models],1).byte().cpu()


@torch.no_grad()
def benchmark(api,models,z):
    """Real no-query comparison, with the same source records and all three actual readers."""
    encode=checked_frontend(tuple(m[2] for m in models))
    def original():
        return torch.stack([api.decide(model,func(z),"lora") for _,model,func in models],1).byte().cpu()
    def faster():
        return shared_decisions(api,models,z)
    base=original()
    ref=encode(z)
    for _,_,func in models:
        if not torch.equal(ref,func(z)):
            raise ValueError("changed calibrated source input")
    if not torch.equal(faster(),base):
        raise ValueError("changed E112 source decisions")
    values=[[],[]]
    for i in range(6):
        for j in (i%2,1-i%2):
            torch.cuda.synchronize()
            start=time.perf_counter()
            pred=(original,faster)[j]()
            torch.cuda.synchronize()
            values[j].append((time.perf_counter()-start)*1000)
            if not torch.equal(base,pred):
                raise ValueError("decision mismatch")
    a,b=[float(np.median(v)) for v in values]
    return dict(batch=len(z),repeats=6,original_ms=a,shared_ms=b,speedup=a/b,
                identical=True,decisions=3*len(z),timings_ms=values)
