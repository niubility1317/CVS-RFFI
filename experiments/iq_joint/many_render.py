"""Add two independent draws per scene including the existing matched pair, source only."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import bindings as b
import pairs
from many import SEED, RUN


def original_layout(groups, nL):
    rng = np.random.default_rng(b.SEED)
    order = rng.permutation(np.resize(np.arange(3),len(groups)))
    mate = np.arange(len(groups))
    for g in np.unique(groups):
        for mask in (mate<nL,mate>=nL):
            ids = rng.permutation(np.flatnonzero((groups==g)&mask))
            left,right = ids[::2],ids[1::2]
            mate[left],mate[right] = right,left
            order[right] = order[left]
    return mate,order


def scene_order(start,slot,kind):
    return b.VIEWS[1+(int(start)+slot)%3+3*kind]


def render_block(span):
    lo,hi = span
    out = np.empty((hi-lo,5,2,2,b.N[domain]),np.complex64)
    for j in range(lo,hi):
        for slot in range(1,6):
            for kind in range(2):
                scene = scene_order(levels[j],slot,kind)
                key = f"many-{SEED}-{min(j,mates[j])}-{slot}-{kind}"
                out[j-lo,slot-1,kind] = pairs.render(domain,packets[j],key,groups[j],scene)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite extra observations")
    return out


def prepare(side):
    global packets,groups,domain,mates,levels
    domain = side
    src = b.source_parent(side)
    folder = b.RUNS/RUN/side
    pairs.api = b.sim_imports()
    xl,rl,_ = b.roles(side,"L_s")
    xu,ru,_ = b.roles(side,"U_s")
    keep = np.setdiff1d(np.arange(len(xu)),b.held_ids(side))
    packets = np.concatenate([xl,xu[keep]])
    groups = np.concatenate([rl,ru[keep]])
    mates,levels = original_layout(groups,len(xl))
    if not np.array_equal(mates,np.load(src/"mate.npy",allow_pickle=False)):
        raise ValueError("Physical group mismatch")
    old = np.load(src/"pairs.npy",mmap_mode="r",allow_pickle=False)
    # Check the assignment of the two retained slots before extending the grid.
    for j in [0,len(xl),len(packets)-1]:
        for kind in range(2):
            key = f"fit-{min(j,mates[j])}-{kind}"
            raw = pairs.render(side,packets[j],key,groups[j],scene_order(levels[j],0,kind))
            np.testing.assert_allclose(raw,old[j,1+2*kind:3+2*kind],rtol=1e-5,atol=2e-6)
    shape = (len(packets),5,2,2,b.N[side])
    file = folder/"many.npy"
    if file.exists():
        raise FileExistsError(file)
    buf = np.lib.format.open_memmap(file,mode="w+",dtype=np.complex64,shape=shape)
    spans = [(i,min(i+8,len(buf))) for i in range(0,len(buf),8)]
    workers = 12 if side=="lora" else 6
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("fork")) as pool:
        for (lo,hi),block in zip(spans,pool.map(render_block,spans),strict=True):
            buf[lo:hi] = block
            if lo%2048==0 or hi==len(buf):
                print("EXTRA",side,hi,len(buf),flush=True)
    buf.flush()
    b.save(folder/"many.json",dict(side=side,source=str(src),seed=SEED,views=12,
           scenes=list(b.VIEWS[1:]),repeats=2,L=len(xl),U=len(keep),held=300,
           shape=shape,target_reads=0,U_label_reads=0))
