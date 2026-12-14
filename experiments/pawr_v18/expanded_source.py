"""Expanded train-only U adapter for the N607 practical replay; no previous model weights."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import torch


def inventory(v,project,side,fit,rows):
    provider = v.h.weak.base.parent.marginal.q.ratio.adoption
    blocked = set(fit["physical_u_rows"][rows].tolist())
    if len(blocked)!=1200:
        raise ValueError("Invalid decision and calibration roles")
    for group in v.u.held_groups(project,side):
        for bank,keys,_ in group:
            blocked.update(bank["physical_u_rows"][keys].tolist())
    for bank,keys in v.h.a.panels(project,side):
        blocked.update(bank["physical_u_rows"][keys].tolist())
    if side=="wisig":
        root = project/"runs"/provider.WISIG_CACHE/"cache/train"
        selected = np.flatnonzero(np.load(root/"roles.npy",allow_pickle=False)=="U_s")
        x = np.load(root/"clean.npy",mmap_mode="r",allow_pickle=False)
        collection = np.stack([np.load(root/(k+".npy"),allow_pickle=False)[selected] for k in ("rx","day")],1)
        _,groups = np.unique(collection, axis=0, return_inverse=True)
        mask = ~np.isin(selected,list(blocked))
        ids,groups = selected[mask],groups[mask]
        z = x[ids,0]+1j*x[ids,1]
    elif side=="lora":
        root = v.q.dual.identity.lora_source(project)
        x = np.load(root/"U_s_packets.npy",mmap_mode="r",allow_pickle=False)
        with np.load(root/"U_s_metadata.npz",allow_pickle=False) as meta:
            if "y" in meta.files or len(x)!=len(meta["ids"]):
                raise ValueError("Require hidden source role")
            ids = np.setdiff1d(np.arange(len(x)),list(blocked))
            groups,z = meta["rx_i"][ids],x[ids]
    else:
        raise ValueError(side)
    if set(ids.tolist()) & blocked or len(ids)+len(blocked)!={"wisig":56700,"lora":25200}[side]:
        raise ValueError("Physical holdout not disjoint or source contract differs")
    z = np.ascontiguousarray(z,dtype=np.complex64)
    z /= np.maximum(1.e-7,np.mean(abs(z)**2,axis=1,keepdims=True)**.5)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite U")
    print("TRAIN_ONLY",side,len(ids),"excluded",len(blocked),flush=True)
    return ids,groups,z


def simulate(span):
    # CPU-only fork workers inherit the source arrays read-only, never run Torch or CUDA.
    start,stop = span
    result = np.empty((2,2,stop-start,_x.shape[-1]),dtype=np.complex64)
    for i in range(start,stop):
        session = "source-u-"+str(int(_groups[i]))
        for j in range(2):
            env = _scenes[_order[i]+1+3*j]
            if _sim is None:
                pair = _replay.replay_lora(_x[i],session,int(_ids[i])+10_000_000,env)
            else:
                pair = _replay.replay_wisig(_x[i],session,"fit","route-u-"+str(_ids[i]),env,_sim)
            result[j,:,i-start] = pair
    return result


def tensor(z):
    return torch.view_as_complex(torch.frombuffer(bytearray(z.tobytes()),dtype=torch.float32).view(*z.shape,2))


def source_pairs(v,project,side,fit,rows):
    global _ids,_groups,_x,_scenes,_sim,_replay,_order
    _ids,_groups,_x = inventory(v,project,side,fit,rows)
    api = v.q.prior.prev
    _scenes,_replay = v.q.dual.bench.SCENES,api.replay
    _sim = None
    if side=="wisig":
        _sim = _replay.archive_channel(project/"releases"/_replay.WISIG_GENERATOR/"code/leo_practical/channel.py")
    _order = np.random.default_rng(api.SEED).permutation(np.resize(np.arange(3),len(_x)))
    y = np.empty((2,2,*_x.shape),dtype=np.complex64)
    spans = [(i,min(i+64,len(_x))) for i in range(0,len(_x),64)]
    with ProcessPoolExecutor(5,mp_context=get_context("fork")) as pool:
        for (a,b),block in zip(spans,pool.map(simulate,spans),strict=True):
            y[:,:,a:b] = block
            if a%2048==0:
                print("PAIRED",b,len(_x),flush=True)
    clean = tensor(_x)
    del _x
    return [(clean,clean,clean),*((tensor(z[0]),tensor(z[1]),clean) for z in y)]
