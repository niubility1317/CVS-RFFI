"""Single-GPU source-only training. Cache the frozen backbone's moments once per side."""
import time
from pathlib import Path
import sys
import torch
import numpy as np
import bindings as b
from fit import policy, export
from bench_profile import get_model
from calibration import ARMS, RUN, ORIGINAL, Calibration, evidence, patch_stats, objective, BATCH, SEED, EPOCHS


@torch.no_grad()
def cache_scales(model,side,bank,widths):
    features = {n:[] for n in widths}
    stats = {n:[] for n in widths}
    for lo in range(0,len(bank),32):
        packets = torch.from_numpy(bank[lo:lo+32].copy()).cuda()
        x = packets[:,0]
        # Twelve distinct views and one clean record. Weight clean twice in the schedule.
        y = torch.cat((packets[:,1::2],x[:,None]),1)
        s = torch.cat((packets[:,2::2],x[:,None]),1)
        target = x[:,None].expand_as(y) if side=="wisig" else s
        for obs,received,ref in zip(*(z.flatten(0,1).split(32) for z in (y,s,target)),strict=True):
            full,_,_,(base,first,second) = model.training_parts(obs)
            a,basis = first-base,second-base
            for n in widths:
                features[n].append(evidence(obs,base,a,basis,n))
                stats[n].append(patch_stats(ref,full,a,basis,obs,received,n))
        if lo%512==0:
            print("CACHE",side,lo+len(x),flush=True)
    table = {}
    for n in widths:
        x,st = torch.cat(features.pop(n)),torch.cat(stats.pop(n))
        if not (torch.isfinite(x).all() and torch.isfinite(st).all()):
            raise FloatingPointError("Nonfinite training moments")
        table[n] = x,st
    return table


def train(root,side):
    folder = root/RUN
    bank = np.load(folder/(side+"-train.npy"),mmap_mode="r",allow_pickle=False)
    if bank.shape!=(2048,25,b.N[side]) or bank.dtype!=np.complex64:
        raise ValueError("Expected the selected in-domain training panel")
    parent = get_model(root,side,"N5")
    parent_params = sum(p.numel() for p in parent.parameters())
    start = time.monotonic()
    x,st = cache_scales(parent,side,bank,(64,))[64]
    del parent
    torch.cuda.synchronize()
    overhead = time.monotonic()-start
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,len(x),overhead,flush=True)
    heads = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        heads[arm] = Calibration(arm).cuda()
    opt = torch.optim.AdamW([dict(params=m.parameters()) for m in heads.values()],
                            lr=.001,weight_decay=.0005,fused=True)
    ids = torch.arange(2048*13,device="cuda")
    ids = torch.cat((ids,ids[12::13]))
    steps = EPOCHS*len(ids)//BATCH
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1e-5)
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    run_start = time.monotonic()
    for epoch in range(EPOCHS):
        for ix in ids[torch.randperm(len(ids),device="cuda",generator=rng)].split(BATCH):
            opt.zero_grad(set_to_none=True)
            features,stats = x[ix],st[ix]
            losses = torch.stack([objective(a,h(features),stats) for a,h in heads.items()])
            losses.sum().backward()
            # Each optimizer group has disjoint tensors and independent gradient clipping.
            norms = torch.stack([torch.nn.utils.clip_grad_norm_(h.parameters(),1.) for h in heads.values()])
            if not (losses.isfinite().all() & norms.isfinite().all()).item():
                raise FloatingPointError("Nonfinite calibration step")
            opt.step()
            sched.step()
        print("EPOCH",side,epoch+1,losses.detach().tolist(),flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-run_start
    for arm,h in heads.items():
        out = folder/"trained"/side/arm
        out.mkdir(parents=True,exist_ok=False)
        export(out/"head.pt",h)
        count = sum(p.numel() for p in h.parameters())
        b.save(out/"frozen.json",dict(side=side,stage=arm,steps=steps,epochs=EPOCHS,seed=SEED,
               params=parent_params+count,trainable=count,parent=(b.RUNS/ORIGINAL/side/"N5").as_posix(),
               source=(b.PARENT/side).as_posix(),extra=(b.RUNS/ORIGINAL/side).as_posix(),
               reader_seed=2026092701 if side=="wisig" else 2026092702,teacher=False,
               U_label_reads=0,target_reads=0,L=512,U=1536,corrupt_views=12,
               cache_seconds=overhead,seconds=elapsed,peak_MiB=torch.cuda.max_memory_allocated()//2**20))
    print("FROZEN",side,len(heads),steps,elapsed,flush=True)


if __name__=="__main__":
    policy()
    for side in b.SIDES:
        train(Path(sys.argv[1]),side)
