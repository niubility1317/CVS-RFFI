"""Generate a new WiSig training bank in physical IQ order, never reuse old IQ weights."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import bindings as b
import pairs
import many
from many_render import original_layout, scene_order
from physical_traces import summarize, FIELDS


def physical_groups(rx,nL):
    mates,levels = original_layout(rx,nL)
    ids = np.arange(len(rx))
    if (np.any(rx[mates]!=rx) or np.any(mates==ids) or not np.array_equal(mates[mates],ids)
            or np.any((mates<nL)!=(ids<nL))):
        raise ValueError("Physical pairs must share receiver and role")
    return mates,levels


def render(span):
    lo,hi=span
    iq=np.empty((hi-lo,6,2,2,256),np.complex64)
    tags=np.empty((hi-lo,6,2,4,16),np.float32)
    for j in range(lo,hi):
        idx=min(j,mates[j])
        for slot in range(6):
            for kind in range(2):
                scene=scene_order(levels[j],slot,kind)
                key=f"many-{many.SEED}-{idx}-{slot}-{kind}" if slot else f"fit-{idx}-{kind}"
                y,s,w,meta,t=pairs.render("wisig",packets[j],key,groups[j],scene,trace_only=True)
                iq[j-lo,slot,kind]=y,s
                tags[j-lo,slot,kind]=summarize(w,meta,t)
    if not np.isfinite(iq).all() or not np.isfinite(tags).all():
        raise ValueError("Nonfinite simulation")
    return lo,hi,iq,tags


def prepare():
    global packets,groups,mates,levels
    if b.PARENT!=b.RUNS/b.RX_RUN:
        raise ValueError("Physical bank requires a new output root")
    out=b.PARENT/"wisig"
    pairs.api=b.sim_imports()
    xl,rl,_=b.roles("wisig","L_s")
    xu,ru,_=b.roles("wisig","U_s")
    held=b.held_ids("wisig")
    keep=np.setdiff1d(np.arange(len(xu)),held)
    if len(keep)!=56400 or not np.all(np.unique(ru[held],return_counts=True)[1]==60):
        raise ValueError("Incorrect physical held groups")
    packets=np.concatenate((xl,xu[keep]))
    groups=np.concatenate((rl,ru[keep]))
    mates,levels=physical_groups(groups,len(xl))
    n=len(packets)
    for name,a in (("mate",mates),("held",held),("receiver",groups)):
        with (out/(name+".npy")).open("xb") as f:
            np.save(f,a,allow_pickle=False)
    def buf(name,shape,dtype):
        return np.lib.format.open_memmap(out/(name+".npy"),mode="w+",dtype=dtype,shape=shape)
    base=buf("pairs",(n,5,256),np.complex64)
    extra=buf("many",(n,5,2,2,256),np.complex64)
    traces=buf("trace",(n,6,2,4,16),np.float32)
    base[:,0]=packets/np.sqrt(np.mean(abs(packets)**2,axis=1,keepdims=True))
    spans=[(i,min(n,i+16)) for i in range(0,n,16)]
    with ProcessPoolExecutor(max_workers=10,mp_context=get_context("fork")) as pool:
        for lo,hi,iq,tags in pool.map(render,spans):
            base[lo:hi,1:]=iq[:,0].reshape(hi-lo,4,256)
            extra[lo:hi]=iq[:,1:]
            traces[lo:hi]=tags
            if lo%4096==0 or hi==n:
                print("PHYSICAL_RX",hi,n,flush=True)
    for a in (base,extra,traces):
        a.flush()
    held_root=out/"R0"
    held_root.mkdir()
    for scene in b.VIEWS[1:]:
        records=np.stack([pairs.render("wisig",xu[j],"held-"+str(j),ru[j],scene) for j in held])
        if records.shape!=(300,2,256) or not np.isfinite(records).all():
            raise ValueError("Bad physical held inputs")
        with (held_root/(scene+".npy")).open("xb") as f:
            np.save(f,records,allow_pickle=False)
    common=dict(side="wisig",L=len(xl),U=len(keep),held=len(held),target_reads=0,U_label_reads=0)
    b.save(out/"pairs.json",dict(common,views=2,seed=b.SEED,shape=base.shape))
    b.save(out/"many.json",dict(common,views=12,source=str(out),seed=many.SEED,shape=extra.shape))
    b.save(out/"complete.json",dict(common,block=64,fields=FIELDS,source=str(out),extension=str(out),
           seed=b.SEED,extra_seed=many.SEED,observations=12*n,shape=traces.shape,
           binding="IQ, signal and trace from the same simulator call"))
    b.save(out/"bank.json",dict(common,observations=12*n,physical_pair_count=n//2,
           same_receiver_pairs=int(np.sum(groups==groups[mates]))//2,
           binding="IQ storage physical IDs",held_receivers=np.unique(ru[held],return_counts=True)[1].tolist()))
