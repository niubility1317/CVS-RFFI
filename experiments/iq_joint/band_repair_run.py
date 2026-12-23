"""Fit from the original paired source bank; predict and score in separate processes."""
import sys
import time

import numpy as np
import torch

import band_repair as q
import bindings as b
import btf23_factor_run as large
import pagr_direct_run as direct
import pagr_edit_balance_run as gain
import pagr_lcf_gain_run as compact
from fit import export, load, policy
from lcd6_shared_dispatch import dispatch
from sfx5_mobile import size

ROOT = b.RUNS/"20261224-phase1-iq-band-wisig-lora-m32-r01"
BASES = {"PGT2":compact.ROOT,"BTL1":large.ROOT}
EXPECTED = {"PGT2":(159189,28283),"BTL1":(159934,28442)}


def backbone(side, name):
    if side not in b.SIDES or name not in BASES:
        raise ValueError("Unknown side or parent")
    if name == "PGT2":
        return gain.restore(side,name,root=compact.ROOT)
    return large.restore(side,name)


def signature(side, k):
    parent = q.CONFIG[k][0]
    return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=parent,
                parent=str(BASES[parent]/side/parent/"final.pt"),seed=2026122201,
                packets=4800,source_observations=62400,noise_pairs=28800,
                target_reads=0,U_label_reads=0,f_updated=False,new_steps=0)


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Invalid side, parent, or fit")
    name = q.CONFIG[k][0]
    core = (gain.q.EditBalance(name,b.N[side]) if name=="PGT2" else large.q.Factor(name,b.N[side]))
    model = load(d/"final.pt",q.Subband(k,core,b.N[side])).eval().requires_grad_(False)
    if any(meta[field]!=value for field,value in size(model).items()):
        raise ValueError("Inconsistent export size")
    return model


@torch.no_grad()
def prepare(side):
    ids = direct.physical(side)
    y,x,_ = direct.inputs(side,0,ids)
    sample = y[:4].cuda()
    for g,name in enumerate(q.PARENTS):
        net = backbone(side,name).cuda()
        k = q.group_keys(g)[-1]
        m = q.Subband(k,net,b.N[side]).eval().cuda()
        z = net(sample)
        torch.testing.assert_close(m(sample),z)
        moments = q.Moments(sample.device)
        pair = torch.cat((sample,y[1800:1804].cuda()))
        moments.add(pair,net(pair),x[:1].cuda().expand_as(pair),True)
        m.coeff.copy_(moments.solve(q.PLANS[-1]))
        torch.testing.assert_close(m(sample)[:1],m(sample[:1]),rtol=.001,atol=.001)
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,name,flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,parents=list(BASES),target_reads=0,
           U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))


@torch.no_grad()
def fit(side,g):
    start = time.monotonic()
    keys = q.group_keys(g)
    net = backbone(side,q.PARENTS[g]).cuda()
    ids = direct.physical(side)
    stats = q.Moments("cuda")
    step = 12 if side=="lora" else 96
    for j in range(16):
        y,x,_ = direct.inputs(side,j,ids)
        if not torch.equal(y[3600:],x):
            raise ValueError("Wrong clean packet order")
        for ix in torch.arange(1800).split(step):
            pair = torch.cat((y[ix],y[ix+1800])).cuda()
            clean = x[ix//6].repeat(2,1).cuda()
            stats.add(pair,net(pair),clean,True)
        for a in x.split(step*2):
            a = a.cuda()
            stats.add(a,net(a),a,False)
        print("SOURCE",side,g,j+1,stats.count,stats.pairs,flush=True)
    if (stats.count,stats.pairs)!=(62400,28800):
        raise ValueError("Incomplete source bank")
    elapsed = time.monotonic()-start
    net = net.cpu()
    for k in keys:
        m = q.Subband(k,net,b.N[side]).eval()
        m.coeff.copy_(stats.solve(q.CONFIG[k][1:]).cpu())
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",m)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(m),fit_seconds=elapsed,
               file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("FROZEN",side,k,flush=True)


def score_one(side,k,*,folder=ROOT,keys=q.KEYS):
    from score_lcd6_shared import HISTORY, validate, load as truth, score, compare
    if k not in keys:
        raise ValueError("Unknown calibrated output")
    sys.path.insert(0,str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    archive = HISTORY/"official-target.zip" if side=="lora" else None
    dest = folder/side/k
    pred,ids = validate(dest,side,k,groups)
    refs = {}
    for name,path in BASES.items():
        base,order = validate(path/side/name,side,name,groups)
        if any(not np.array_equal(ids[g],order[g]) for g in groups):
            raise ValueError("Different physical packet order")
        if name=="PGT2" and not np.array_equal(pred[:,:,0],base[:,:,0]):
            raise ValueError("Frozen reader differs from PGT2")
        refs[name] = base
    _,labels,strata = truth(dest,side,k,archive)
    result = {}
    for name,base in refs.items():
        if int((base[1:,:,1]==labels).sum()) != EXPECTED[name][int(side=="lora")]:
            raise ValueError("Changed six-view baseline: "+name)
        result[name] = compare(pred,base,labels,strata["rx"])
        result[name]["raw_changes"] = int((pred[:,:,0]!=base[:,:,0]).sum())
    score(dest,side,k,archive)
    b.save(dest/"paired.json",result)


def tasks():
    return gain.tasks(root=ROOT,recipe=q)


def required(stage,side):
    return {"prepare":(3200,4200),"fit":(3700,5200),"predict":(4400,6400)}[stage][int(side=="lora")]


class Capacity:
    def __init__(self,budget=required):
        self.since = {}
        self.budget = budget

    def __call__(self,job,running):
        _,stage,(_,side,_),_,_ = job
        occupied = {gpu for _,gpu,_,_ in running.values()}
        choices = direct.bank.gpu_choices(job,running,budget=self.budget)
        now = time.monotonic()
        old = self.since.get((stage,side),{})
        ready = {g:old.get(g,now) for g in choices if g not in occupied}
        self.since[stage,side] = ready
        return [g for g,t in ready.items() if now-t>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),2*len(q.KEYS),"band_repair_run.py","band_repair_run.py",set,Capacity())
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong dataset")
        if mode=="score":
            score_one(side,key)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="fit":
                fit(side,int(key[1:]))
            elif mode=="predict":
                direct.predict(side,int(key[1:]),root=ROOT,recipe=q,loader=restore)
            else:
                raise ValueError("Wrong task")
