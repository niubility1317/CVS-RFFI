"""Physical pairs are generated only from source roles; R0 uses separate held U."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys
import numpy as np
import torch
from bindings import ROOT, SEED, N, VIEWS, roles, held_ids, sim_imports, save


def render(side, x, key, group, scene, exact=False, *, trace_only=False):
    from leo_practical.channel import Config, ChannelStream, normalize_input, receiver_for_session, stable_seed
    lora=side=="lora"
    cfg=Config(fs_hz=1e6 if lora else 25e6, fc_hz=868.1e6 if lora else 2462e6,
        scenario=scene, processing_route="full", mode="post_sync", equalization_enabled=False,
        reference_snr_db=30., boundary="require_context" if lora else "reflect")
    stream=ChannelStream(cfg,stable_seed(SEED,side,"source-only",scene,key),
                         receiver_for_session(cfg,SEED,side+"/source/"+str(group)))
    x,_=normalize_input(x)
    d=cfg.fractional_delay_half_length if lora else 0
    base=np.pad(x,(0,d)) if lora else x
    context=np.zeros(stream.history_size,dtype=x.dtype) if lora else None
    obs,meta,trace=stream.process(base,preceding_context=context,return_traces=True,return_operator=exact or trace_only)
    window=slice(d,d+len(x))
    if meta["channel_equalization_applied"] or meta["numerical_filter_latency_samples"]!=24:
        raise ValueError("Unexpected numerical aperture")
    s=api.replay.split_received(obs,meta,trace)[window]
    if trace_only:
        return obs[window],s,window,meta,trace
    if exact:
        a,err=api.action_from_trace(x,window,0 if lora else stream.history_size,meta,trace)
        return obs[window],s,a,err
    return obs[window],s


def batch(span):
    lo,hi=span
    out=np.empty((hi-lo,5,N[domain]),np.complex64)
    for j in range(lo,hi):
        x=packets[j]
        out[j-lo,0]=x/np.sqrt(np.mean(abs(x)**2))
        for k in range(2):
            scene=VIEWS[1+int(scene_order[j])+3*k]
            out[j-lo,1+k*2:3+k*2]=render(domain,x,f"fit-{min(j,mate[j])}-{k}",groups[j],scene)
    return out


def prepare(side,root):
    global packets,groups,domain,scene_order,mate
    domain=side
    xl,rl,_=roles(side,"L_s")
    xu,ru,_=roles(side,"U_s")
    keep=np.setdiff1d(np.arange(len(xu)),held_ids(side))
    packets=np.concatenate([xl,xu[keep]])
    groups=np.concatenate([rl,ru[keep]])
    rng=np.random.default_rng(SEED)
    scene_order=rng.permutation(np.resize(np.arange(3),len(packets)))
    mate=np.arange(len(packets))
    for group in np.unique(groups):
        for role_mask in (mate<len(xl),mate>=len(xl)):
            ids=rng.permutation(np.flatnonzero((groups==group)&role_mask))
            a,b=ids[:len(ids)//2*2:2],ids[1::2]
            mate[a],mate[b]=b,a
            scene_order[b]=scene_order[a]
    with (root/"mate.npy").open("xb") as f:
        np.save(f,mate,allow_pickle=False)
    shape=(len(packets),5,N[side])
    if (root/"pairs.npy").exists():
        raise FileExistsError("Training pairs exist")
    buf=np.lib.format.open_memmap(root/"pairs.npy",mode="w+",dtype=np.complex64,shape=shape)
    spans=[(i,min(i+32,len(buf))) for i in range(0,len(buf),32)]
    with ProcessPoolExecutor(max_workers=5,mp_context=get_context("fork")) as pool:
        for (a,b),data in zip(spans,pool.map(batch,spans),strict=True):
            if not np.isfinite(data).all():
                raise FloatingPointError("Non-finite source pairs")
            buf[a:b]=data
            if a%1536==0 or b==len(buf):
                print("PAIR_PROGRESS",side,b,len(buf),flush=True)
    buf.flush()
    save(root/"pairs.json",dict(side=side,L=len(xl),U=len(keep),views=2,held=300,
        shape=shape,seed=SEED,target_reads=0,U_label_reads=0))


@torch.no_grad()
def oracle(side,root):
    xu,rx,_=roles(side,"U_s")
    idx=held_ids(side)
    max_error=0.
    for view in VIEWS[1:]:
        waves=[]
        for i in range(0,len(idx),4):
            ids=idx[i:i+4]
            items=[render(side,xu[j],"held-"+str(j),rx[j],view,True) for j in ids]
            raw=api.iq(np.stack([a[0] for a in items]))
            signal=api.iq(np.stack([a[1] for a in items]))
            A=api.SimulatorAction.pack([a[2] for a in items],raw.device)
            zero=raw.real.new_zeros((len(ids),1))
            v=torch.stack((raw,signal,api.solve(raw,A,zero),api.solve(signal,A,zero)),1)
            if not torch.isfinite(v).all():
                raise FloatingPointError("R0")
            waves.append(np.from_dlpack(v.contiguous().cpu()).copy())
            max_error=max(max_error,max(a[3] for a in items))
        with (root/(view+".npy")).open("xb") as file:
            np.save(file,np.concatenate(waves),allow_pickle=False)
        print("EXACT",side,view,len(idx),max_error,flush=True)
    save(root/"exact.json",dict(n=len(idx),max_error=max_error,role="held source U"))


if __name__=="__main__":
    stage,side=sys.argv[1:]
    api=sim_imports()
    if stage=="pairs":
        prepare(side,ROOT/side)
    elif stage=="oracle":
        oracle(side,ROOT/side/"R0")
    else:
        raise ValueError(stage)
