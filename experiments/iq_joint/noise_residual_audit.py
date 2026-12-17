"""Held source diagnosis only. Never gets called by the deployable network."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import bindings as b
from export_unified_g import native_model
from fit import policy
from frozen_guide_run import FrozenStudy
from iq_inverse import power
from noise_reentry import support,split,rms
from noise_reentry_run import RUN
from predict import decide

SEED=2026122901


def controls(y,s,estimate,generator):
    n=y-s
    e=y-estimate-s
    def norm(x):
        return power(x).sum(1,True).sqrt()
    alpha=(e*s.conj()).sum(1,True)/power(s).sum(1,True).clamp_min(1.e-12)
    mask=support(s)
    inside=split(e,mask)
    outside=e-inside
    a=alpha*s
    full=dict(observed=y,signal=s,estimated=y-estimate,reverse=s-e,gain=s+a,
              no_gain=s+e-a,inside=s+inside,outside=s+outside,
              scaled_noise=s+n*norm(e)/norm(n).clamp_min(1.e-12))
    yfft=torch.fft.fft(e,norm="ortho")
    for i in range(3):
        rnd=torch.rand(e.shape,device=e.device,generator=generator)*6.283185307179586
        random=torch.fft.ifft(yfft*torch.complex(rnd.cos(),rnd.sin()),norm="ortho")
        gaussian=torch.randn(e.shape,dtype=e.dtype,device=e.device,generator=generator)
        full[f"phase{i}"]=s+random
        full[f"white{i}"]=s+gaussian*norm(e)/norm(gaussian).clamp_min(1.e-12)
        full[f"rotate_in{i}"]=s+split(random,mask)+outside
        full[f"rotate_out{i}"]=s+inside+split(random,~mask)
    return full


@torch.no_grad()
def measure(side,views):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    if side not in b.SIDES or not set(views)<=set(b.VIEWS[1:]):
        raise ValueError("Only the pre-existing source panel is allowed")
    x=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    x=x/rms(x)
    if len(x)!=300:
        raise ValueError("Wrong source panel")
    folder=b.source_parent(side)/"R0"
    root=b.RUNS/RUN
    net=native_model(side,"NRE0",root).cuda().eval().requires_grad_(False)
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    recovered=b.read(root/side/"NRE0"/"receiver.json")
    read=lambda v:decide(ref,exact(v),side)
    result=[]
    for scene in views:
        rng=torch.Generator(device="cuda").manual_seed(SEED+b.VIEWS.index(scene))
        bank=np.load(folder/(scene+".npy"),mmap_mode="r",allow_pickle=False)
        data={}
        for start in range(0,len(x),24):
            sl=slice(start,start+24)
            y,s=b.tensor(bank[sl,0]),b.tensor(bank[sl,1])
            clean=read(x[sl])
            base,ordinary,_=net.baseline(y,estimate=True)
            waves=controls(y,s,ordinary.mean(0),rng)
            restored=net.baseline(waves["estimated"])
            pred=read(restored)
            source=read(net.baseline(s))
            for key,w in waves.items():
                if key=="observed":
                    out=read(base)
                elif key=="estimated":
                    out=pred
                elif key=="signal":
                    out=source
                else:
                    out=read(net.baseline(w))
                if not w.isfinite().all():
                    raise FloatingPointError("Non-finite source experiment")
                after=out==clean
                e=w-s
                e0=waves["estimated"]-s
                ratio=power(e).sum(1)/power(e0).sum(1).clamp_min(1.e-18)
                if key.startswith(("phase","white","rotate_")) or key in ("scaled_noise","reverse"):
                    torch.testing.assert_close(ratio,torch.ones_like(ratio),rtol=2.e-4,atol=1.e-5)
                values=torch.stack(((read(w)==clean).float(),after.float(),((pred!=clean)&after).float(),
                    ((pred==clean)&~after).float(),((source!=clean)&after).float(),
                    ((source==clean)&~after).float(),power(e).sum(1),power(y-s).sum(1),ratio),1)
                data.setdefault(key,[]).append(values.cpu())
        for key,entries in data.items():
            total=torch.cat(entries).double()
            direct,agreement,fix,harm,win,loss,err,noise,ratio=total.sum(0).tolist()
            record=dict(side=side,view=scene,case=key,n=len(total),direct=int(direct),restored=int(agreement),
                        fix_vs_estimated=int(fix),harm_vs_estimated=int(harm),
                        fix_vs_signal=int(win),harm_vs_signal=int(loss),
                        error=err,noise=noise,mean_relative_power=ratio/len(total))
            result.append(record)
            prior={"observed":"prior","estimated":"NRE0","signal":"true_noise"}.get(key)
            if prior and record["restored"]!=recovered[scene]["outcomes"][prior]["agree"]:
                raise ValueError((scene,key,"unmatched reference agreement"))
        print("HELD_ANALYSIS",side,scene,len(data),flush=True)
    guard.end_reader(ref)
    return result


if __name__=="__main__":
    policy()
    side=sys.argv[1]
    part=int(sys.argv[2])
    if part not in (0,1):
        raise ValueError("Unexpected partition")
    rows=measure(side,b.VIEWS[1+part::2])
    with Path(sys.argv[3]).open("x") as f:
        json.dump(rows,f,allow_nan=False)
