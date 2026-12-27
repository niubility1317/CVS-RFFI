"""Paper ablations. One process per independent fit or prediction, one scheduler."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import paper_main as paper  # adds the pinned BAG42 release behind this directory
import numpy as np
import torch
from torch import nn
import bindings as b
import btl1_adaptive as gain
import btl1_adaptive_run as bag
import btl1_residual_run as student
from fit import load, export, policy
from sfx5_mobile import size
from lcf_prune_run import benchmark
from predict import decide

RUN = "20261223-phase1-pagr-ablation-wisig-lora-m58-r01"
ROOT = b.RUNS / RUN
BASELINES = {"wisig": b.RUNS / paper.RESIDUAL, "lora": b.RUNS / paper.RUN}
SEEDS = paper.SEEDS
C = ("C0","C1","C2","C3","C4","C5")
READS = ("A1","A2","A3","A4","A4b","A5","A6","B1","B2","B3","B4")
COLUMNS = {"B1":[75], "B2":list(range(64,76)), "B3":[*range(64),75]}
GROUPS = ("AB", *C)
RECIPE = ("BLR22",1.,1.4,.5)


def modes(group):
    if group == "AB":
        return READS
    if group not in C:
        raise ValueError(group)
    return tuple(group+"_"+x for x in ("unit","fixed","adaptive"))


class LocalAndMLP(nn.Module):
    """Remove only cross-cycle attention, including its norm and projections."""
    def __init__(self, block):
        super().__init__()
        self.local, self.mlp = block.local, block.mlp

    def forward(self,x):
        x = x+self.local(x)
        return x+self.mlp(x)


def configure(model, group):
    if group not in C:
        raise ValueError(group)
    model.ablation = group
    if group == "C4":
        model.core.refinement_steps = 1
    if group == "C5":
        layers = model.core.layers
        if [i for i,v in enumerate(layers) if getattr(v,"across",False)] != [0,2]:
            raise ValueError("Unexpected axial topology")
        for i in (0,2):
            layers[i] = LocalAndMLP(layers[i])
    return model


def signature(side,group):
    return dict(**student.signature(side,"BLR22"),ablation=group,
                iterations=1 if group=="C4" else 2, cross_cycle=group!="C5")


def validate(side,group,meta):
    if group not in C or any(meta.get(k)!=v for k,v in signature(side,group).items()):
        raise ValueError("Invalid source fit")
    if meta["parameters"] != (525179 if group=="C5" else 558715):
        raise ValueError("Unexpected student size")


def student_model(group,n,teacher=None):
    return configure(student.q.Student("BLR22",n,teacher),group)


def train(side,group):
    folder=ROOT/side/group
    def accumulate(net,key,*args):
        return student.q.accumulate(net,"BLR22",*args)
    student.bank.fit(side,group,root=ROOT,factory=student_model,recipe=student.q,
                     signature=signature,validate=validate,parent_loader=student.parent,
                     source_loader=student.source,full_teacher=True,accumulate=accumulate)
    meta=b.read(folder/"frozen.json")
    validate(side,group,meta)
    model=load(folder/"final.pt",student_model(group,b.N[side])).cuda().eval().requires_grad_(False)
    coef,count=gain.fit(model,bag.source_batches(side))
    if count!=62400:
        raise ValueError("Wrong source population")
    net=configure(gain.Adaptive("BAG42",b.N[side]),group).eval().requires_grad_(False)
    net.core.load_state_dict(model.core.state_dict(),strict=True)
    net.adjust.weight.copy_(coef[:,:-1])
    net.adjust.bias.copy_(coef[:,-1])
    export(folder/"calibrated.pt",net)
    b.save(folder/"calibration.json",dict(side=side,group=group,observations=count,
           target_reads=0,U_label_reads=0,**size(net)))
    print("CALIBRATION_COMPLETE",side,group,count,flush=True)


def restrict(lhs,rhs,count,cols):
    # Principal submatrix of the 4-direction joint system, not a masked full solution.
    indices = torch.tensor([j+76*i for i in range(4) for j in cols],device=lhs.device)
    values = gain.solve(lhs[indices][:,indices],rhs[indices],count)
    coef = torch.zeros(4,76)
    coef[:,cols] = values.reshape(4,len(cols))
    return coef


@torch.no_grad()
def restricted_fits(side):
    folder = ROOT/side/"AB"
    folder.mkdir()
    model = bag.restore(side,"BAG42").cuda()
    total = torch.zeros(4,device="cuda",dtype=torch.float64)
    def accumulate(x):
        total.add_(model.adjust(x).clamp(-.6,.6).double().sum(0))
    lhs,rhs,count = gain.moments(model,bag.source_batches(side),observe=accumulate)
    if count!=62400:
        raise ValueError("Missing calibration records")
    weights={k:restrict(lhs,rhs,count,j) for k,j in COLUMNS.items()}
    # Match the *deployed*, clipped response mean on source observations.
    weights["B4"]=torch.zeros(4,76)
    weights["B4"][:,-1]=(total/count).cpu().float()
    with (folder/"heads.pt").open("xb") as f:
        torch.save(weights,f)
    b.save(folder/"calibration.json",dict(side=side,group="AB",observations=count,
           columns=COLUMNS,source_mean_shift=weights["B4"][:,-1].tolist(),target_reads=0,U_label_reads=0))


def read_model(side,group):
    folder=ROOT/side/group
    info=b.read(folder/"calibration.json")
    if (info["side"],info["group"],info["observations"],info["target_reads"],info["U_label_reads"])!=(side,group,62400,0,0):
        raise ValueError("Invalid calibration")
    if group=="AB":
        net=bag.restore(side,"BAG42")
        heads=torch.load(folder/"heads.pt",map_location="cpu",weights_only=True)
        if set(heads)!=set(READS[-4:]):
            raise ValueError("Missing restricted model")
        return net.cuda(),{k:v.cuda() for k,v in heads.items()}
    validate(side,group,b.read(folder/"frozen.json"))
    net=configure(gain.Adaptive("BAG42",b.N[side]),group)
    net=load(folder/"calibrated.pt",net).eval().requires_grad_(False)
    if size(net)["parameters"]!=info["parameters"]:
        raise ValueError("Wrong calibrated model size")
    return net.cuda(),{}


def expand(net,group,y,heads):
    # Capture the original components on the same pass as the deployed gain features.
    initial,logit=net.core.observe(y)
    out,obs,z,edits,h=net.run(y,initial,logit)
    pack=gain.packet_features(initial,logit,out,obs,z,edits,h)
    _,dirs,x,_=pack
    shift=net.adjust(x)
    fixed=out+(.4*dirs[:,2:]).sum(1)
    if group=="AB":
        result=dict(A1=initial,A2=obs,A3=z,A4=z+edits[:,0],A4b=z+edits[:,1],A5=out,A6=fixed)
        for key,coef in heads.items():
            result[key]=gain.render(pack,lambda t:nn.functional.linear(t,coef[:,:75],coef[:,75]),RECIPE)
    else:
        result=dict(zip(modes(group),(out,fixed,gain.render(pack,net.adjust,RECIPE)),strict=True))
    return result,shift


def source_sample(side):
    ids=student.bank.bank.r.bank.ids_for(side)
    return student.source(side,0,ids)["data"]["y"][:36].cuda()


def smoke(side):
    # Unlabeled source only, using the actual BTL1 and deployed BAG42 checkpoints.
    teacher=student.parent(side)
    net=bag.restore(side,"BAG42").cuda()
    y=source_sample(side)[:2]
    reader,exact,transform,guard=student.bank.first.frozen_reader(side)
    with torch.no_grad():
        empty={k:torch.zeros(4,76,device=y.device) for k in COLUMNS}
        empty["B4"]=torch.zeros(4,76,device=y.device)
        ys,_=expand(net,"AB",y,empty)
        torch.testing.assert_close(ys["B1"],ys["A6"],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(net(y),gain.render(gain.packet(net,y),net.adjust,RECIPE))
        decide(reader,exact(net(y)),side)
    for group in C:
        model=student_model(group,b.N[side],teacher)
        validate(side,group,dict(**signature(side,group),**size(model)))
    guard.end_reader(reader)
    b.save(ROOT/side/"source.json",dict(target_reads=0,U_label_reads=0,side=side,teacher="BTL1",
           anchor="BAG42",seed=student.SEED,groups=GROUPS,status="PASS"))
    print("SOURCE_CHECKPOINT_PASS",side,flush=True)


@torch.no_grad()
def predict(side,group):
    net,heads=read_model(side,group)
    paired_predict(side, group, ROOT, RUN, net, heads, modes(group), expand, source_sample)


@torch.no_grad()
def paired_predict(side, group, root, run, net, heads, names, render, sample, *, only_view=None,batch=None):
    """One blind pass over the paper cohort. Only benchmark deployment models."""
    folder=root/side/group
    models=list(paper.readers(side))
    if [s for s,_,_ in models]!=list(SEEDS):
        raise ValueError("Missing original PAMF reader")
    if sample is not None:
        ref,exact=models[0][1:]
        perf=benchmark({group:net},sample(side),exact,ref,side)[group]
        perf.update(gpu=torch.cuda.get_device_name(),reader=SEEDS[0],peak_MiB=torch.cuda.max_memory_allocated()//2**20)
        b.save(folder/"cost.json",perf)
    if batch is None:
        batch=16 if side=="lora" else 128
    values={}
    if only_view is not None and only_view not in b.VIEWS:
        raise ValueError("Unknown paper view")
    observations=(paper.paper_windows(only_view=only_view) if side=="wisig"
                  else b.observed(side,panel=False,only_view=only_view))
    start=time.monotonic()
    for cohort,view,raw,ids in observations:
        n=b.SPLITS[cohort] if side=="wisig" else 2000
        if len(raw)!=n:
            raise ValueError("Missing target records")
        pred,adjust=[],[]
        for i in range(0,n,batch):
            y=b.tensor(raw[i:i+batch])
            ys,shift=render(net,group,y,heads)
            if tuple(ys)!=names:
                raise ValueError("Unexpected output order")
            # Keep paired outputs on the same packets, in original order.
            signals=torch.cat([ys[k] for k in names])
            if not torch.isfinite(signals).all() or not torch.isfinite(shift).all():
                raise FloatingPointError("Bad waveform")
            rows=[]
            for seed,model,encode in models:
                labels=torch.cat([decide(model,encode(chunk),side) for chunk in signals.split(2*batch)])
                rows.append(labels.view(len(names),len(y)).T)
            pred.append(torch.stack(rows,1).to(torch.uint8).cpu())
            adjust.append(shift.cpu())
            if i%(batch*128)==0:
                print("BATCH",side,group,cohort,view,i,n,flush=True)
        key=cohort+"__"+view
        values[key]=np.asarray(torch.cat(pred).tolist(),dtype=np.uint8)
        values[key+"__shift"]=np.asarray(torch.cat(adjust).tolist(),dtype=np.float32)
        if ids is not None and view=="clean":
            values[cohort+"__ids"]=ids
        print("PREDICT",side,group,cohort,view,n,round(time.monotonic()-start,1),flush=True)
    with (folder/"predictions.npz").open("xb") as f:
        np.savez_compressed(f,**values)
    views = b.VIEWS if only_view is None else (only_view,)
    b.save(folder/"complete.json",dict(run=run,side=side,group=group,views=views,outputs=names,
        seeds=SEEDS,reference=BASELINES[side].name,truth_read=False,seconds=time.monotonic()-start))
    print("PREDICTIONS_FROZEN",side,group,flush=True)


def tasks():
    jobs=[]
    for side in ("lora","wisig"):
        def add(stage,key,deps,files):
            name=side+"-"+stage+"-"+key
            args=[side,key] if stage=="score" else [stage,side,key]
            jobs.append((name,stage,args,[side+"-"+x for x in deps],[ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for group in GROUPS:
            add("fit",group,["prepare-source"],[group+"/calibration.json"])
            add("predict",group,["fit-"+group],[group+"/complete.json",group+"/predictions.npz"])
            add("score",group,["predict-"+group],[group+"/summary.csv",group+"/scored.json"])
        add("score","summary",["score-"+g for g in GROUPS],["contrasts.csv","summary.csv","report.md"])
    return jobs


class Capacity:
    def __init__(self):
        self.last={}
        self.when=0.

    def __call__(self,job,running):
        _,stage,(_,side,group),_,_=job
        now=time.monotonic()
        if now-self.when>2:
            self.when=now
            out=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free",
                                         "--format=csv,noheader,nounits"],text=True)
            current={int(i):int(m) for i,m in (line.split(",") for line in out.splitlines())}
            self.ready={i:min(m,self.last.get(i,0)) for i,m in current.items()}
            self.last=current
        used={g for _,g,_,_ in running.values()}
        need=(6900 if stage=="fit" and group in C else 4150) if side=="lora" else 2450
        return [i for i,m in sorted(self.ready.items(),key=lambda x:-x[1]) if i not in used and m>=need]


if __name__=="__main__":
    if len(sys.argv)==1:
        from lcd6_shared_dispatch import dispatch
        dispatch(ROOT,tasks(),58,"pagr_ablate.py","pagr_ablate_score.py",set,Capacity())
    else:
        stage,side,group=sys.argv[1:]
        if side not in b.SIDES or (group not in GROUPS and stage!="prepare"):
            raise ValueError("Not in ablation matrix")
        policy()
        if side=="wisig":
            import rx_run
            rx_run.bind()
        if stage=="prepare":
            smoke(side)
        elif stage=="fit":
            if group=="AB":
                restricted_fits(side)
            else:
                train(side,group)
        elif stage=="predict":
            predict(side,group)
        else:
            raise ValueError(stage)
