import sys
import math
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque

import numpy as np
import torch
from prior import source_prior
from torch.nn import functional as F

from common import (PROJECT, BASE, BANK, SEED, BATCHES, N, K, RUN, DATA, check, read,
                    save, source, validate_bank, reader_api)
from rec_model import unit, distance
from objective import Training


def tensor(a):
    # Torch 2.1 on N607 has no working NumPy 2.x bridge.
    a = np.ascontiguousarray(a)
    dtype = {"complex64":torch.complex64,"int64":torch.int64,"float32":torch.float32}[a.dtype.name]
    return torch.frombuffer(bytearray(a.tobytes()),dtype=dtype).view(a.shape)


def checked(side, y, t):
    n = N[side]
    perm = t["permutation"]
    tx = t["tx"].astype(np.int64).reshape(40)
    ids = t["ids"].ravel()
    mask = ids < 4*BATCHES[side]
    rx_values = np.array([1,3,4,6,8] if side == "wisig" else [0,1,2,3,4])
    rx = np.searchsorted(rx_values,t["rx_i"].ravel()).astype(np.int64)
    check(y.shape == (120,n) and t["clean"].shape == (10,4,n)
          and np.array_equal(np.sort(perm),np.arange(120)) and len(np.unique(ids)) == 40
          and mask.sum() == 4 and np.all(tx[~mask] == -1)
          and np.all((tx[mask] >= 0) & (tx[mask] < K[side]))
          and np.array_equal(rx_values[rx], t["rx_i"].ravel())
          and len(np.unique(tx[mask])) == 2 and len(np.unique(rx[mask])) == 2
          and len(set(zip(tx[mask],rx[mask]))) == 4, "bad IQ/role/rectangle")
    return [tensor(a) for a in (y,t["clean"].reshape(40,n),np.argsort(perm).astype(np.int64),
                                 tx,rx,t["physics"].reshape(40,3,-1))]


def batches(side, arm, visit, offset=0):
    bank = source(side,arm)
    validate_bank(side,arm,bank)
    release = str(PROJECT/"releases"/(RUN+"-release"))
    if release not in sys.path:
        sys.path.insert(0,release)
    from experiments.pagr_teacher_precompute import batches as retrieve
    return retrieve(bank,visit,offset)


def stream(side, arm, visit, offset):
    iterator = batches(side,arm,visit,offset)
    location = BASE/"pairs"
    metadata = read(location/"complete.json")
    check(metadata["side"]==side and metadata["source"]==str(source(side,arm))
          and metadata["role"]=="L_s" and metadata["cycle"]==2,"hardware bank")
    block = {}
    def fetch(j):
        start = time.perf_counter()
        y,t = next(iterator)
        first = j-j%5
        if not block or j==first:
            home = location/f"v{visit}"/f"b{first:04d}"
            for key in ("pair","kernel","taps","image","quiet"):
                block[key] = np.load(home/(key+".npy"),mmap_mode="r",allow_pickle=False)
        extra = [tensor(block[k][j%5]) for k in ("pair","kernel","taps","image","quiet")]
        data = [a.pin_memory() for a in checked(side,y,t)+extra]
        return data, time.perf_counter()-start
    with ThreadPoolExecutor(1) as pool:
        pending = deque()
        for j in range(offset, BATCHES[side]):
            while len(pending) < min(3,BATCHES[side]-j):
                pending.append(pool.submit(fetch,j+len(pending)))
            start = time.perf_counter()
            data, decode = pending.popleft().result()
            yield j, data, decode, time.perf_counter()-start


def guidance(api, side):
    ref, exact, projector = api.b.get_reader(side)
    ref.eval().requires_grad_(False)
    def project(x):
        return api.b.forward(ref,projector(x),side)
    def evaluate(x):
        return api.b.forward(ref,exact(x),side)
    return project,evaluate


def smoke(side, arm, folder):
    # Source only, exactly once per side, run before the first fit.
    y,t = next(batches(side,arm,0))
    data = checked(side,y,t)
    x = data[0][:4].cuda().requires_grad_()
    guide, exact = guidance(reader_api(side),side)
    logits, h = guide(x)
    with torch.no_grad():
        official, _ = exact(x)
    check(official.shape == logits.shape == (4,K[side]) and torch.isfinite(official).all(), "reader")
    grad, = torch.autograd.grad(logits.square().mean()+h.square().mean(),x)
    check(torch.isfinite(grad).all() and grad.abs().max()>0, "bad guidance gradient")
    source_prior()
    print("SOURCE_SMOKE_PASS",side,"query=0",float((official-logits).abs().mean()),flush=True)
    save(folder/"smoke.json",dict(side=side,query_reads=0,status="PASS"))


def checkpoint(folder,net,opt,steps):
    tmp = folder/"resume.tmp"
    torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict(),steps=steps,
                    rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                    support=getattr(net,"support",[]),rotation=getattr(net,"rotation",0)),tmp)
    tmp.replace(folder/"resume.pt")


def fit(side,arm,folder,restart=None):
    folder.mkdir()
    # Import the source reader before any archived module adjusts sys.path.
    batches(side,arm,0)
    guide, exact = guidance(reader_api(side),side)
    torch.manual_seed(SEED)
    net = Training(side,arm).cuda()
    prior = torch.load(BASE/side/"prior.pt",map_location="cpu",weights_only=True)
    check((prior["side"],prior["cycle"],prior["n"]) == (side,2,BATCHES[side]*40),"wrong prior")
    net.teacher.basis.copy_(prior["basis"])
    net.teacher.power.copy_(prior["power"])
    if arm=="RX":
        with torch.no_grad():
            _,sample = guide(net.teacher.basis[:,0].conj()[None].repeat(2,1 if side=="wisig" else 8))
        net.domain = torch.nn.Linear(sample.shape[1],5,device="cuda")
    opt = torch.optim.AdamW(net.parameters(),lr=.00018,weight_decay=.01,fused=True)
    count = BATCHES[side]
    total = 6*count
    step = 0
    if restart is not None:
        # Only a new, explicitly registered replacement root can use an earlier checkpoint.
        cfg = read(restart/"config.json")
        check((cfg["side"],cfg["arm"],cfg["seed"],cfg["bank"]) ==
              (side,arm,SEED,str(source(side,arm))),"incompatible parent")
        state = torch.load(restart/"resume.pt",map_location="cpu",weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda"])
        step = state["steps"]
        if arm=="OPEN" and step%count:
            net.support = [[x.cuda() for x in rows] for rows in state["support"]]
            net.rotation = state["rotation"]
        del state
    params = sum(p.numel() for p in net.teacher.parameters())
    save(folder/"config.json",dict(run=RUN,side=side,arm=arm,seed=SEED,params=params,cycle=2,
         bank=str(source(side,arm)),total_steps=total,start_step=step,reader=(2026092701 if side=="wisig" else 2026092702),
         guide=True,query_reads=0,u_tx_reads=0,precision="bf16 autocast, FP32 IQ and loss"))
    clock = time.perf_counter
    stats = np.zeros(4)
    acc = torch.zeros(12,device="cuda")
    timing = []
    started = last = clock()
    since = step
    for visit in range(step//count,6):
        if arm=="OPEN" and not step%count:
            net.reset_support()
        for j, cpu, decode, wait in stream(side,arm,visit,step%count):
            lr = .00018*min(1.,(step+1)/200)*(.08+.92*.5*(1+math.cos(math.pi*step/total)))
            opt.param_groups[0]["lr"] = lr
            events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            events[0].record()
            data = [a.cuda(non_blocking=True) for a in cpu]
            events[1].record()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss, components = net(data,guide)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            events[2].record()
            timing.append(events)
            acc += components
            step += 1
            stats[:2] += [decode,wait]
            if step in (1,12,40) or step%100 == 0 or j+1 == count:
                torch.cuda.synchronize()
                stats[2:] += np.sum([[a.elapsed_time(b),b.elapsed_time(c)] for a,b,c in timing],0)*.001
                timing.clear()
                values = (acc/(step-since)).tolist()
                check(all(map(math.isfinite,values)), "nonfinite loss")
                now = clock()
                peak = torch.cuda.max_memory_reserved()//2**20
                row = dict(visit=visit,batch=j+1,step=step,total=total,lr=lr,losses=values,
                           peak_mib=peak,seconds=now-started,steps_s=(step-since)/(now-last),
                           decode_wait_h2d_train_s=stats.tolist())
                tmp = folder/"progress.tmp"
                save(tmp,row)
                tmp.replace(folder/"progress.json")
                print("FIT",step,total,round(row["steps_s"],2),peak,*[round(v,5) for v in values],flush=True)
                acc.zero_()
                since,last = step,now
            if (j+1)%500 == 0 or j+1 == count:
                checkpoint(folder,net,opt,step)
    check(step == total,"missing visits")
    net.eval().requires_grad_(False)
    with (folder/"teacher.pt").open("xb") as file:
        torch.save(dict(side=side,arm=arm,teacher=net.teacher.state_dict()),file)
    save(folder/"frozen.json",dict(step=step,visit=5,batch=count,cycle=2,query_reads=0,
         seconds=clock()-started,peak_mib=torch.cuda.max_memory_reserved()//2**20,params=params,
         decode_wait_h2d_train_s=stats.tolist(),source=read(folder/"config.json")))
    from validation import validate
    validate(net,side,arm,folder,exact,batches,checked,tensor)
