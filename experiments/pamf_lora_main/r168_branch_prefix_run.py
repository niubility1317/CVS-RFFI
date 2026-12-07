"""Train first-stage operator branches with matched same-packet source scoring."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .r168_branch_prefix import BranchModel, Protection, direct_action
from .r168_shared_factorial import source_checkpoint
from .r168_shared_source_run import (
    BATCH, SIDES, VIEWS, atomic, bind_simulator, classify, evaluation_case, iq, panel,
    probe_loss, read, relative, replay, scoring_reader, shared, write,
)
from .r168_shared_trainable import energy, solve
from .simulator_joint_restorer import SimulatorAction


SEED = 2026120744
STEPS = 300
ANCHOR_STEPS = 120
MODES = ("raw", "exact_subtract", "exact_r168", "timing_oracle_z", "phase_oracle_z",
         "joint_oracle_z", "timing_iq", "phase_iq", "joint_iq", "protected_iq")
TESTS = (*VIEWS, "timing_only", "phase_only")


def squared_error(wave, truth):
    return (energy(wave-truth)/energy(truth).clamp_min(1e-6)).flatten()


def controlled(clean, reflect, component=None, rng=None):
    n = len(clean)
    def uniform(low, high):
        return low + (high-low)*torch.rand(n, device=clean.device, generator=rng)

    case = torch.arange(n, device=clean.device) % 4
    timing = uniform(-7., 7.) * ((case == 1) | (case == 3))
    drift = uniform(-.8, .8) * ((case == 1) | (case == 3))
    phase = uniform(-1., 1.) * ((case == 2) | (case == 3))
    slope = uniform(-1.2, 1.2) * ((case == 2) | (case == 3))
    gain = uniform(-.38, .35) * ((case == 2) | (case == 3))
    if component == "timing_only":
        timing = uniform(-7., 7.)
        drift = uniform(-.8, .8)
        phase, slope, gain = (torch.zeros_like(timing) for _ in range(3))
    elif component == "phase_only":
        timing, drift = (torch.zeros_like(timing) for _ in range(2))
        phase, slope, gain = uniform(-1.,1.), uniform(-1.2,1.2), uniform(-.38,.35)
    params = (timing, drift, phase, slope, gain)
    truth = direct_action(*params, clean.size(-1), reflect)
    z = truth.apply(clean)
    if component is not None:
        return z, truth
    noise = torch.complex(torch.randn_like(clean.real), torch.randn_like(clean.real))
    noise = noise * (.04 * (case != 0))[:,None] * energy(z).clamp_min(1e-6).sqrt()
    return z+noise, z, truth, params


def synthetic_loss(model, clean):
    y, z, _, true = controlled(clean, model.reflect)
    params, logits, _ = model.controls(y)
    coarse = true[0].round().long()+16
    # Capture-frame timing and gain/phase are supervised separately.
    scalar = ((params[0]-true[0]).square().mean()/16. +
              sum((actual-expected).square().mean() for actual,expected in zip(params[1:],true[1:])))
    return .15*F.cross_entropy(logits,coarse) + .3*scalar + relative(model.action(y,params,"joint").apply(clean),z)


def practical_loss(model, batch, final):
    clean, pair, signal, bank, known = batch
    y = pair[:, int(final)]
    params, _, _ = model.controls(y)
    act = model.action(y,params,"joint")
    obj = .35*probe_loss(act,bank,known)+.6*relative(act.apply(clean),signal)
    if final:
        zero=y.real.new_zeros((len(y),1))
        obj = obj+.25*relative(solve(signal,act,zero),clean)
    return obj


def pick(tensors, index):
    indices=torch.as_tensor(index.tolist(), dtype=torch.long, device=tensors[0].device)
    return tuple(value.index_select(0,indices) for value in tensors)


@torch.no_grad()
def gate_batch(model, dataset):
    x,pair, *_ = dataset
    result = [[],[],[],[]]
    for start in range(0,len(x),BATCH):
        s=slice(start,start+BATCH)
        y=pair[s,0]
        params,_,stats=model.controls(y)
        restored=model.restore(y,params,"joint")
        change = (energy(restored-y)/energy(y).clamp_min(1e-6)).sqrt()
        values=torch.stack(params,-1)/stats.new_tensor((32.,2.,3.14159265,6.2831853,1.))
        code=torch.cat((stats,values,change),-1)
        gain = squared_error(y,x[s])-squared_error(restored,x[s])
        clean = (energy(y-x[s]).flatten() < 1e-10)
        for dest,val in zip(result,(code,gain,clean,change.flatten()),strict=True):
            dest.append(val)
    return tuple(torch.cat(data) for data in result)


def fit_gate(model, training, calibration):
    gate=Protection().cuda()
    x,gain,_,_=gate_batch(model,training)
    labels=(gain>.015).float()
    opt=torch.optim.AdamW(gate.parameters(),lr=.003)
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        loss=F.binary_cross_entropy_with_logits(gate.risk(x)[:,0],labels)
        loss.backward()
        opt.step()
    code, improvement, clean, _=gate_batch(model,calibration)
    with torch.no_grad():
        confidence=gate.risk(code)[:,0].sigmoid()
        best=(0.,None,0)
        for cutoff in (.5,.6,.7,.8,.9,.95,.99):
            use=confidence>cutoff
            if bool((use & clean).any()):
                continue
            utility=float(improvement[use].sum())
            if utility > best[0]:
                best=(utility,cutoff,int(use.sum()))
    return gate,best,dict(n=len(code), clean=int(clean.sum()), fit_positive=int(labels.sum()))


def open_training(parent, side):
    with np.load(parent/f"{side}-source-u.npz", allow_pickle=False) as saved:
        matrix = tuple(iq(saved[f"arr_{i}"]) for i in range(5))
    n = shared.WIDTH[side]
    if tuple(x.shape for x in matrix)!=((320,n),(320,2,n),(320,n),(320,4,n),(320,4,n)):
        raise ValueError("Source preparation is outside the fixed native contract")
    blocks = np.arange(320).reshape(5,64)
    return (pick(matrix,blocks[:,:44].ravel()), pick(matrix,blocks[:,44:56].ravel()),
            pick(matrix,blocks[:,56:].ravel()))


@torch.no_grad()
def smoke(rt, side, f):
    source,ids,_=shared.source_access(rt, Path(rt["project"]), side)
    reader=scoring_reader(rt,side)
    y=iq(replay.protocol.original.packets(source,ids[:2],side))
    params,_,_=f.controls(y)
    classify(reader,f.restore(y,params,"joint"),side)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS",side,y.shape[-1],flush=True)


def fit(rt, side):
    bind_simulator(rt)
    parent=source_checkpoint(rt)
    root=Path(rt["run_root"])/side
    torch.manual_seed(SEED)
    # Reinitialize from the registered shared seed, before reading any training data.
    model=BranchModel(side=="wisig").cuda()
    smoke(rt,side,model.eval())
    model.train()
    fit_data,gate_data,calibration=open_training(parent,side)
    rng=np.random.default_rng(SEED)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    start=perf_counter()
    seen=set()
    for step in range(STEPS):
        if step==ANCHOR_STEPS:
            opt.param_groups[0]["lr"]=.0004
        indices=rng.choice(len(fit_data[0]),BATCH,replace=False)
        seen.update(indices.tolist())
        batch=pick(fit_data,indices)
        opt.zero_grad(set_to_none=True)
        value=synthetic_loss(model,batch[0])
        if step>=ANCHOR_STEPS:
            value=value+practical_loss(model,batch,step>=220)
        if not torch.isfinite(value):
            raise FloatingPointError("Nonfinite source branch loss")
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        if step==0 or (step+1)%20==0:
            print("SOURCE_STEP",side,step+1,float(value.detach()),flush=True)
    model.eval()
    gate,calibrated,gate_info=fit_gate(model,gate_data,calibration)
    utility, threshold, selected = calibrated
    with (root/"model.pt").open("xb") as out:
        torch.save(dict(model=model.state_dict(),gate=gate.state_dict()),out)
    write(root/"fit.json",dict(status="WEIGHTS_FROZEN",commit=rt["code_commit"],steps=STEPS,
          used=len(seen), threshold=threshold, utility=utility, calibration_selected=selected,
          source_v_reads=0,source_truth_reads=0,target_reads=0, parameters=sum(v.numel() for v in model.parameters()),
          seconds=perf_counter()-start,gate=gate_info))
    print("FROZEN_WEIGHTS",side,threshold,selected,flush=True)


@torch.no_grad()
def predict(rt, side):
    bind_simulator(rt)
    project=Path(rt["project"])
    root=Path(rt["run_root"])/side
    ready=read(root/"fit.json")
    if ready["status"]!="WEIGHTS_FROZEN" or ready["commit"]!=rt["code_commit"]:
        raise ValueError("Missing registered frozen weights")
    saved=torch.load(root/"model.pt",weights_only=True)
    model=BranchModel(side=="wisig").cuda().eval()
    gate=Protection().cuda().eval()
    model.load_state_dict(saved["model"])
    gate.load_state_dict(saved["gate"])
    threshold=float("inf") if ready["threshold"] is None else ready["threshold"]
    shared.source_access(rt,project,side)
    reader=scoring_reader(rt,side)
    ids,rx,day=panel(project,side)
    packets,render=replay.replay_inputs(project,side,ids,rx,day,with_action=True)
    rng=torch.Generator(device="cuda").manual_seed(SEED+1)
    all_y, all_active=[],[]
    for view in TESTS:
        group, activated=[],[]
        for start in range(0,len(ids),BATCH):
            part=range(start,min(start+BATCH,len(ids)))
            registered=view in VIEWS
            cases=[evaluation_case(packets[i],view if registered else "clean",
                      lambda i=i:render(i,view),side) for i in part]
            x,y,z = (iq(np.stack([case[i] for case in cases])) for i in range(3))
            if registered:
                known=SimulatorAction.pack([case[3] for case in cases],y.device)
            else:
                z,known=controlled(x,model.reflect,view,rng)
                y=z
            params,_,stats=model.controls(y)
            no_noise=y.real.new_zeros((len(y),1))
            oracle=solve(z,known,no_noise)
            iq_modes=tuple(model.restore(y,params,k) for k in ("timing","phase","joint"))
            ideal_modes=tuple(model.restore(y,params,k,z) for k in ("timing","phase","joint"))
            confidence=gate(stats,params,y,iq_modes[-1]).sigmoid()
            protected,active=gate.select(y,iq_modes[-1],confidence,threshold)
            waves=(y,z,oracle,*ideal_modes,*iq_modes,protected)
            group.append(np.stack([classify(reader,out,side) for out in waves]))
            activated.extend(active.tolist())
        all_y.append(np.concatenate(group,axis=1))
        all_active.append(activated)
        print("SOURCE_VIEW_FROZEN",side,view,len(ids),sum(activated),flush=True)
    with (root/"predictions.npz").open("xb") as out:
        np.savez(out,ids=ids,rx=rx,day=day,decisions=all_y,active=all_active)


def score(rt):
    from .unified_inherited_v_truth import source_truth

    root,project=Path(rt["run_root"]),Path(rt["project"])
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or read(root/"state.json")["status"]!="PREDICTIONS_FROZEN":
        raise ValueError("Only independent CPU can read truth after both sides freeze")
    frozen={}
    for side in SIDES:
        with np.load(root/side/"predictions.npz",allow_pickle=False) as data:
            frozen[side]=[data[key] for key in ("ids","rx","day","decisions","active")]
        ids,rx,day,y,active=frozen[side]
        if not all(np.array_equal(a,b) for a,b in zip((ids,rx,day),panel(project,side),strict=True)):
            raise ValueError("Source V physical order mismatch")
        if y.shape!=(len(TESTS),len(MODES),len(ids)) or active.shape!=(len(TESTS),len(ids)):
            raise ValueError("Incomplete decision coverage")
    rng=np.random.default_rng(SEED+2)
    results={}
    for side,(ids,rx,day,y,active) in frozen.items():
        truth=source_truth(project,side,ids,rx)
        hits=y==truth
        strata=[np.flatnonzero(rx==key) for key in np.unique(rx)]
        draws=np.concatenate([rng.choice(row,(2000,len(row))) for row in strata],axis=1)
        def summarize(rows):
            data=hits[rows]
            counts={}
            for i,name in enumerate(MODES):
                delta=data[:,i].astype(np.int8)-data[:,0]
                interval=np.quantile(100*delta.mean(0)[draws].mean(-1),[.025,.975])
                counts[name]=dict(correct=int(data[:,i].sum()),net=int(delta.sum()),
                                  fixed=int((delta>0).sum()),harmed=int((delta<0).sum()),
                                  ci95_pp=interval.tolist())
            return dict(count=int(data.shape[0]*data.shape[-1]),modes=counts, active=int(active[rows].sum()))
        detail={name:summarize([i]) for i,name in enumerate(TESTS)}
        six=summarize(list(range(1,len(VIEWS))))
        results[side]=dict(views=detail,six=six,
                           passed=bool(six["modes"]["protected_iq"]["net"]>0 and
                               detail["clean"]["modes"]["protected_iq"]["net"]>=-1))
    write(root/"scores.json",dict(status="SOURCE_SCORED",truth_last=True,target_reads=0,results=results))
    print("SOURCE_TRUTH_LAST_COMPLETE",len(SIDES),len(TESTS),len(MODES),flush=True)


def dispatch(runtime,rt,*,pre_prediction_stage="fit"):
    root=Path(rt["run_root"])
    root.mkdir()
    for side in SIDES:
        (root/side).mkdir()
    atomic(root/"state.json",dict(status="RUNNING",target_reads=0))
    def child(stage,side=None):
        gpu=rt["gpus"][side] if side else ""
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",
                 MKL_NUM_THREADS="2")
        folder=root/side if side else root
        args=[rt["python"],"-u","-m",rt["runner"],stage,str(runtime)]
        if side:
            args.append(side)
        with (folder/f"{stage}.log").open("x") as log:
            p=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT)
            print("WORKER",stage,side,p.pid,gpu,flush=True)
            if p.wait():
                raise RuntimeError(f"{stage}/{side} failed")
    def run_side(side):
        child(pre_prediction_stage,side)
        child("predict",side)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(run_side,side) for side in SIDES]
            for future in futures:
                future.result()
        atomic(root/"state.json",dict(status="PREDICTIONS_FROZEN",target_reads=0))
        child("score")
        atomic(root/"state.json",dict(status="SOURCE_SCORED",truth_last=True,target_reads=0))
    except (RuntimeError,OSError,ValueError) as err:
        atomic(root/"state.json",dict(status="TECHNICAL_FAILURE",reason=str(err),target_reads=0))
        raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("dispatch","fit","predict","score"))
    parser.add_argument("runtime",type=Path)
    parser.add_argument("side",nargs="?",choices=SIDES)
    a=parser.parse_args()
    rt=read(a.runtime)
    if a.stage=="dispatch":
        dispatch(a.runtime,rt)
    elif a.stage=="score":
        score(rt)
    else:
        {"fit":fit,"predict":predict}[a.stage](rt,a.side)


if __name__=="__main__":
    main()
