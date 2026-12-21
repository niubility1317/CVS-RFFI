"""Source U only. Inspect frequency drift and projection leakage, never test examples."""
import json
import math
import sys

import torch
from torch.nn import functional as F
import twc_cycle_modes_run as task
from sfx5_mobile import phase_fit, rms


def drift(z,pilot,refine):
    # The estimate uses only one packet and the fixed source pilot.
    v = (z*pilot.conj()).reshape(len(z),-1,64).mean(-1)
    corr = (v[:,1:]*v[:,:-1].conj()).mean(1)
    omega = torch.angle(corr)
    if refine:
        step = 2
        while step<=v.size(1)//2:
            c = (v[:,step:]*v[:,:-step].conj()).mean(1)
            error = torch.angle(c*torch.exp(-1j*omega*step))
            omega = omega+error/step
            step *= 2
        turns = omega*v.size(1)/(2*math.pi)
        omega *= turns.square()/(turns.square()+.12**2)
    return omega/64


@torch.no_grad()
def stabilized(z,pilot):
    # Compare residual of a complex tone to a constant over disjoint 64-point windows.
    # Include a penalty for the fitted slope and for noisy short apertures.
    v = (z*pilot.conj()).reshape(len(z),-1,64).mean(-1)
    r = drift(z,pilot,True)
    t = torch.arange(v.size(1))*64
    before = v.mean(1).abs().square()
    after = (v*torch.exp(-1j*r[:,None]*t)).mean(1).abs().square()
    remaining = (v.abs().square().mean(1)-after).clamp_min(1.e-5)
    gain = v.size(1)*(after-before).clamp_min(0)/remaining
    return r*(gain/(gain+12.)).square()


@torch.no_grad()
def analyze(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    physical = task.prev.bank.r.bank.ids_for(side)
    teacher = task.prev.parent(side)
    prior = task.prev.features.core(teacher).tc.prior.cycle
    n = task.b.N[side]
    frame = task.q.CycleBasis(n)
    captured = frame.fit(prior.basis,prior.eigen)
    pilot = frame.synthesis(torch.eye(64,dtype=torch.complex64)[:1])*math.sqrt(n)
    rows = []
    rng = torch.Generator().manual_seed(task.SEED)
    t = torch.arange(n)-.5*(n-1)
    for shard in range(16):
        store = task.prev.source(side,shard,physical)
        sample,pack = next(task.prev.bank.batches(rng))
        data = store["data"]
        # The last 4 clean controls are excluded from noisy-sample summaries.
        z = data["initial"][sample[:48]]
        y = data["final"][sample[:48]]
        clean = data["y"][3600+pack[:48]]
        z,y,clean = z/rms(z),y/rms(y),clean/rms(clean)
        rate = {
            "constant":torch.zeros(len(z)),
            "pilot":drift(z,pilot,False),
            "refine":drift(z,pilot,True),
            "stable":stabilized(z,pilot),
            "paired_reference":drift(y,clean,True),
        }
        for method,f in rate.items():
            adjusted = y*torch.exp(-1j*f[:,None]*t)
            projected = frame.synthesis(frame.analysis(adjusted))
            error = (adjusted-phase_fit(clean,adjusted)).abs().square().mean(1)
            leak = (adjusted-projected).abs().square().mean(1)
            match = (y.reshape(-1,256)-phase_fit(clean.reshape(-1,256),
                    y.reshape(-1,256))).abs().square().reshape(len(y),-1).mean(1)
            rows.append(dict(side=side,shard=shard,method=method,n=len(z),
                         source_energy=captured,clean_mse=float(error.mean()),
                         median_clean_mse=float(error.median()),leak=float(leak.mean()),
                         phase256_mse=float(match.mean()),turns_abs=float(f.abs().mean()*n/(2*math.pi))))
    return rows


if __name__=="__main__":
    torch.set_num_threads(2)
    for side in ("lora","wisig"):
        print(json.dumps(analyze(side)))
