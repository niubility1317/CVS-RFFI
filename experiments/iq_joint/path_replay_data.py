"""Reproduce the training simulator on source packets. No query or target access."""
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import fingerprint_preserve_run as fp
import many
import pairs
import hard_draws
from iq_inverse import power

RUN="20261217-phase1-iq-path-replay-wisig-lora-m40-r80"
SHARDS=4


def parent(side,index):
    fp.metadata(side,"FP0")
    path=b.RUNS/fp.RUN/side/f"shard{index}.pt"
    record=torch.load(str(path),weights_only=True,map_location="cpu",mmap=True)
    if any(record.get(k)!=v for k,v in fp.header(side,index).items()):
        raise ValueError("Mismatched paired observation bank")
    return record["data"]


def kernels(meta):
    from leo_practical.channel import fractional_delay_kernel
    delays=np.asarray(meta["delays_samples_by_state"])
    width=int(delays.max())+49
    if delays.shape!=(3,3) or meta["numerical_filter_latency_samples"]!=24:
        raise ValueError("Unexpected path layout")
    bank=np.zeros((9,1,width),np.float32)
    for j,lag in enumerate(delays.flatten()):
        bank[j,0,int(lag):int(lag)+49]=fractional_delay_kernel(lag-int(lag),24)
    return torch.tensor(bank[:,:,::-1].copy().tolist(),dtype=torch.float32)


def replay(z,side,bank,h,state):
    # One shared FIR per state and tap. State, path weights, image and AGC are time varying.
    bsz,n=z.shape
    u=torch.view_as_real(z).transpose(1,2).reshape(bsz*2,1,n)
    if side=="wisig":
        u=F.pad(u,(bank.size(2)-1,0),mode="reflect")
    else:
        u=F.pad(u,(bank.size(2)-25,24))
    paths=F.conv1d(u,bank).reshape(bsz,2,3,3,n)
    rows=state.long()[:,None,None,None,:].expand(-1,2,1,3,-1)
    real,imag=paths.gather(2,rows).squeeze(2).unbind(1)
    mixed=(torch.complex(real,imag)*h[:,:3]).sum(1)
    return mixed+h[:,3]*mixed.conj()


def undo_alignment(side,s,x):
    if side=="wisig":
        return torch.ones_like(x)
    c=s*x.conj()
    local=c.reshape(len(c),-1,64).mean(2)
    offset=(local[:,1:]*local[:,:-1].conj()).mean(1,True)
    rad=torch.atan2(offset.imag,offset.real+1.e-7)/64.
    angle=rad*torch.arange(x.size(1),device=x.device)
    rot=torch.complex(angle.cos(),angle.sin())
    factor=rot*((c*rot.conj()).sum(1,True)/power(x).sum(1,True).clamp_min(1.e-6))
    if factor.abs().amin()<1.e-8:
        raise ValueError("Missing phase alignment")
    return factor.reciprocal()


def as_cpu(x,dtype):
    return torch.frombuffer(bytearray(x.tobytes()),dtype=dtype).reshape(x.shape)


def render(side,index,count=None):
    start=time.monotonic()
    data=parent(side,index)
    info=data[-1]
    orig=(info[:,2]<18).nonzero().flatten()
    if count is not None:
        # Check a basic observation and both additional hard scenes.
        orig=torch.stack([(info[:,2]==k).nonzero()[0,0] for k in (0,12,17)])
    ids,_,code,scene=info[orig].unbind(1)
    src=b.source_parent(side)
    mates=np.load(src/"mate.npy",allow_pickle=False)
    xl,rl,_=b.roles(side,"L_s")
    xu,ru,_=b.roles(side,"U_s")
    keep=np.setdiff1d(np.arange(len(xu)),b.held_ids(side))
    packets=np.concatenate((xl,xu[keep]))
    groups=np.concatenate((rl,ru[keep]))
    if len(packets)!=len(mates):
        raise ValueError("Mismatched physical source bank")
    pairs.api=b.sim_imports()
    n=b.N[side]
    size=len(orig)
    h=np.empty((size,4,n),np.complex64)
    state=np.empty((size,n),np.uint8)
    obs=np.empty((size,n),np.complex64)
    clean=np.empty_like(obs)
    signal=np.empty_like(obs)
    for i,(j,k,sc) in enumerate(zip(ids.tolist(),code.tolist(),scene.tolist(),strict=True)):
        first=min(j,mates[j])
        slot,kind=divmod(k,2)
        if k<12:
            key=f"many-{many.SEED}-{first}-{slot}-{kind}" if slot else f"fit-{first}-{kind}"
        else:
            key=hard_draws.draw_key(j,mates[j],k-12)
        x=packets[j]
        y,s,w,m,t=pairs.render(side,x,key,groups[j],b.VIEWS[1+sc],trace_only=True)
        if i==0:
            delay=np.asarray(m["delays_samples_by_state"])
            fir=kernels(m)
        if not np.array_equal(delay,m["delays_samples_by_state"]):
            raise ValueError("Fractional filters changed within one shard")
        obs[i],clean[i],signal[i]=y,x/np.sqrt(np.mean(abs(x)**2)),s
        state[i]=t["state"][w]
        main=t["operator_main"][w]
        gain=10.**(m["agc_gain_db"]/20.)
        h[i,:3]=(gain*t["path_gain"][w]*main)*t["coefficients"][w].T
        h[i,3]=t["operator_image"][w]/main.conj()
        if (i+1)%600==0:
            print("TRACES",side,index,i+1,round(time.monotonic()-start,2),flush=True)
    x,s,y=[as_cpu(z,torch.complex64) for z in (clean,signal,obs)]
    hp,st=as_cpu(h,torch.complex64),as_cpu(state,torch.uint8)
    worst,obs_error=0.,0.
    for start_at in range(0,size,48):
        rows=slice(start_at,start_at+48)
        actual=replay(x[rows],side,fir,hp[rows],st[rows])
        relative=power(actual-s[rows]).sum(1)/power(s[rows]).sum(1).clamp_min(1.e-9)
        if not relative.isfinite().all():
            raise FloatingPointError("Invalid replay")
        worst=max(worst,float(relative.max().sqrt()))
        torch.testing.assert_close(data[2][orig[rows]]*undo_alignment(side,s[rows],x[rows]),
                                   x[rows],atol=1.e-4,rtol=1.e-4)
        obs_error=max(obs_error,float((data[0][orig[rows]]-y[rows]).abs().max()))
    if worst>2.e-5 or obs_error>2.e-6:
        raise ValueError(f"Unmatched exact propagation {worst} or observation {obs_error}")
    print("REPLAYED",side,index,size,worst,obs_error,round(time.monotonic()-start,2),flush=True)
    if count is not None:
        return data,orig,(s,x,hp,st),fir
    mapping=torch.full((len(info),),size,dtype=torch.long)
    mapping[orig]=torch.arange(size)
    twins=((info[:,2]>=18)&(info[:,2]<24)).nonzero().flatten()
    left=(info[:,2]<6).nonzero().flatten()
    if not torch.equal(info[twins],info[left]+torch.tensor([0,0,18,0])):
        raise ValueError("Unexpected noise redraw ordering")
    mapping[twins]=mapping[left]
    # Clean is handled as the identity operator, without adding artificial taps.
    if size!=3600 or not torch.equal(mapping==size,info[:,2]==24):
        raise ValueError("Incomplete replay bank")
    args=dict(fp.header(side,index),from_run=fp.RUN,mapping=mapping,fir=fir,info=info,
              data=(s,x,hp,st),relative=worst,observed=obs_error)
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(args,f)
