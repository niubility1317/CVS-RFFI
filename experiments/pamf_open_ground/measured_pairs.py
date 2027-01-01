"""L-only full-waveform TX variations and symmetric replacement pairs."""
import numpy as np
import torch

from .source import require
from .worker import array

DRAW = 2026127575
PLANS = {"fullRand":["phaseSpread",1,0],"fullRandG":["phaseSpread",1,0],"fullNear":["phaseSpread",1,1],"fullNearG":["phaseSpread",1,1],"halfRand":["phaseSpread",0.5,0],"halfRandG":["phaseSpread",0.5,0],"halfNear":["phaseSpread",0.5,1],"halfNearG":["phaseSpread",0.5,1]}


def pairing(ids, distance):
    """Match only the alternative identity. Neither the original query nor the gallery moves."""
    require(ids.ndim == 2 and ids.shape[1] == 72, 'Expected 12 groups of six radios')
    cols=ids.reshape(-1,12,6).transpose(0,2,1).reshape(-1,12)
    require(np.all(np.diff(np.sort(cols,axis=1),axis=1)>0), 'Repeated enrollment in a step')
    batch=np.arange(len(cols))
    active=np.ones_like(cols,dtype=bool)
    mates=np.empty_like(cols)
    for _ in range(6):
        left=active.argmax(1)
        active[batch,left]=False
        score=distance[cols[batch,left,None],cols]
        right=np.where(active,score,np.inf).argmin(1)
        active[batch,right]=False
        mates[batch,left]=right
        mates[batch,right]=left
    require(np.array_equal(np.take_along_axis(mates,mates,axis=1),
                           np.broadcast_to(np.arange(12),cols.shape)) and
            np.all(mates!=np.arange(12)), 'Replacement roles must be reciprocal')
    d0=distance[cols,cols[:,np.arange(12)^1]]
    d1=distance[cols,np.take_along_axis(cols,mates,axis=1)]
    return np.ascontiguousarray(mates.reshape(-1,6,12).transpose(0,2,1)),float(d0.mean()),float(d1.mean())


def make(cells,original,ids,plan):
    from .radio_variation import direction
    from .radio_stability import PARAMS, direction as stable_direction
    require(cells.shape==(15,6,256) and ids.shape==(5550,432) and
            (plan in PLANS.values() or (plan[0] in PARAMS and plan[1:]==[1,0])),
            'Unexpected L-only role assignment')
    style,portion,near=plan
    mu=cells.mean(1,keepdim=True)
    generator=direction if style=='phaseSpread' else stable_direction
    generated=generator(array(cells).astype(np.complex128),DRAW,1728,style)
    v=torch.utils.dlpack.from_dlpack(np.ascontiguousarray(generated,dtype=np.complex64)).to(cells.device)
    labels=torch.arange(1728,device=cells.device)%6
    rng=np.random.default_rng(DRAW+5)
    flags=np.zeros((288,6),bool)
    for j in range(6):
        flags[rng.permutation(288)[:int(288*portion)],j]=True
    select=torch.tensor(flags.ravel().tolist(),device=cells.device)
    old=.75*(cells-mu)[:,labels]+original
    offsets=torch.where(select[None,:,None],v,old)
    x=torch.view_as_real(offsets.permute(1,0,2).contiguous()).flatten(1)
    gram=x@x.T/(15*256)
    norm=gram.diagonal()
    dist=(norm[:,None]+norm[None,:]-2*gram).clamp_min(0).sqrt()
    require(bool(torch.isfinite(dist).all()), 'Invalid measured identity displacement')
    ix=array(ids)
    swaps,ordinary,closest=pairing(ix[:,:72],array(dist))
    chosen=torch.utils.dlpack.from_dlpack(swaps).to(cells.device) if near else None
    info=dict(empirical_profiles=int(select.sum()),empirical_by_parent=flags.sum(0).tolist(),
              empirical_seed=DRAW,empirical_fraction=portion,construction=style,paired_near=near,
              measured_rms=float((cells-mu).abs().square().mean().sqrt()),
              offset_rms_ratio=float(offsets.abs().square().mean().sqrt()/(cells-mu).abs().square().mean().sqrt()),
              baseline_distance=ordinary,replacement_distance=closest if near else ordinary,
              proposed=int(flags.ravel()[ix].sum()),proposed_registered=int(flags.ravel()[ix[:,:72]].sum()))
    return mu+offsets,chosen,info


def replacement(center, pairs):
    if pairs is None:
        return center.reshape(6,2,6,160).flip(1).reshape_as(center)
    require(pairs.shape==(12,6), 'Wrong replacement map')
    return center.gather(0,pairs[:,:,None].expand(-1,-1,160))
