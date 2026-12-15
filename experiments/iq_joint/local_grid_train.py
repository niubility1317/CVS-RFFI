"""Local GPU, one N5 feature pass for all scales and twelve independent updates."""
from pathlib import Path
import time
import sys
import numpy as np
import torch
import bindings as b
from fit import policy,export
from bench_profile import get_model
from calibration import RUN as DATA, ORIGINAL, BATCH, SEED, EPOCHS
from calibration_local import cache_scales
from local_grid import RUN, WIDTHS, ARMS, make, criterion, spec


def capture(heads,table,opt):
    ids = torch.arange(BATCH,device="cuda")
    def gradient():
        opt.zero_grad(set_to_none=True)
        rows = {w:(x[ids],s[ids]) for w,(x,s) in table.items()}
        losses = []
        for arm,module in heads.items():
            x,st = rows[spec(arm)[0]]
            losses.append(criterion(arm,module(x),st))
        losses = torch.stack(losses)
        losses.sum().backward()
        norms = torch.stack([torch.nn.utils.clip_grad_norm_(h.parameters(),1.) for h in heads.values()])
        return losses,norms
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(3):
            gradient()
        with torch.cuda.graph(graph,stream=stream):
            loss,norms = gradient()
    torch.cuda.current_stream().wait_stream(stream)
    return graph,ids,loss,norms


def train(root,side):
    data = np.load(root/DATA/(side+"-train.npy"),mmap_mode="r",allow_pickle=False)
    if data.shape!=(2048,25,b.N[side]) or data.dtype!=np.complex64:
        raise ValueError("Unexpected training packet bank")
    torch.cuda.reset_peak_memory_stats()
    parent = get_model(root,side,"N5")
    parent_params = sum(p.numel() for p in parent.parameters())
    start = time.monotonic()
    table = cache_scales(parent,side,data,WIDTHS)
    del parent
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,elapsed,flush=True)
    models = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        models[arm] = make(arm).cuda()
    opt = torch.optim.AdamW([dict(params=h.parameters()) for h in models.values()],
                             lr=.001,weight_decay=.0005,fused=True)
    rows = torch.arange(2048*13,device="cuda")
    rows = torch.cat((rows,rows[12::13]))
    steps = EPOCHS*len(rows)//BATCH
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1e-5)
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    start = time.monotonic()
    graph,ids,loss,norms = capture(models,table,opt)
    for epoch in range(EPOCHS):
        for ix in rows[torch.randperm(len(rows),device="cuda",generator=rng)].split(BATCH):
            ids.copy_(ix)
            graph.replay()
            if not (loss.isfinite().all() & norms.isfinite().all()).item():
                raise FloatingPointError("Invalid joint calibration step")
            opt.step()
            sched.step()
        print("EPOCH",side,epoch+1,time.monotonic()-start,loss.tolist(),flush=True)
    torch.cuda.synchronize()
    seconds = time.monotonic()-start
    for arm,h in models.items():
        path = root/RUN/"trained"/side/arm
        path.mkdir(parents=True,exist_ok=False)
        export(path/"head.pt",h)
        count = sum(p.numel() for p in h.parameters())
        w,complex_gain,soft = spec(arm)
        b.save(path/"frozen.json",dict(side=side,stage=arm,steps=steps,epochs=EPOCHS,seed=SEED,
               params=parent_params+count,trainable=count,parent=(b.RUNS/ORIGINAL/side/"N5").as_posix(),
               source=(b.PARENT/side).as_posix(),extra=(b.RUNS/ORIGINAL/side).as_posix(),
               reader_seed=2026092701 if side=="wisig" else 2026092702,teacher=False,
               width=w,complex_gain=complex_gain,soft=soft,U_label_reads=0,target_reads=0,
               L=512,U=1536,corrupt_views=12,cache_seconds=elapsed,seconds=seconds,
               peak_MiB=torch.cuda.max_memory_allocated()//2**20))
    print("FROZEN",side,len(models),seconds,flush=True)


if __name__=="__main__":
    policy()
    for sd in b.SIDES:
        train(Path(sys.argv[1]),sd)
