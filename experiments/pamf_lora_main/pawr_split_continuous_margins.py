"""Determine if dense same-domain teacher margin changes select better IQ interventions."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import torch

from . import pawr_split_directional_dose as d

SEED=2026122163
PARENT="20261212-phase1-pawr-directional-dose-lora-wisig-s2026122143-r01"
COMMIT="e56d826ba766cdf840cc3463b45ebc7e6b844c50"
TAG="PAWR_CONTINUOUS_MARGINS"
POLICIES=("legacy","soft","scaled","curve","near","anchored","free")
PRIMARY="curve"


def source(project):
    root=project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip()!=COMMIT:
        raise ValueError("Unrecognized 2143 action grid")
    return root


def read(root,side,file):
    item=torch.load(root/side/file,map_location="cpu",weights_only=True)
    if item["side"]!=side:
        raise ValueError("Wrong decision side")
    return item


def curve(value):
    # Regress the continuous responses on dose, branch indicators and signed interactions.
    level=torch.tensor([1.,2.,4.],device=value.device,dtype=torch.float64).repeat_interleave(6)/4.
    first=level.new_tensor([0,1,0,0,1,1]).repeat(3)
    other=level.new_tensor([0,0,1,-1,1,-1]).repeat(3)
    terms=torch.stack((torch.ones_like(level),first,other,other.abs(),first*other,first*other.abs()),1)
    design=torch.cat((terms*level[:,None],terms*level[:,None].square()),1)
    design=design-design[:1]
    penalty=torch.diag(level.new_tensor([.006]*4+[.025]*2+[.04]*4+[.1]*2))
    smooth=design@torch.linalg.solve(design.T@design+penalty,design.T)
    return value@smooth.T.float()


def targets(hit,value,enabled):
    # The 2143 training label is hit + .15 * tanh(margin/2); the classifier is never rerun here.
    response=(value-hit.float())/.15
    if response.abs().amax()>1.00001 or not bool(response.isfinite().all()):
        raise ValueError("Incorrect 2143 score encoding")
    soft=(response-response[:,:1])*enabled[:,None]
    scale=(soft.square().mean(1,True)+.01**2).sqrt()
    unit=soft/scale
    return torch.cat((soft,unit,curve(unit)),1)


def fit(values):
    x,hit,value,group,enabled=values
    if x.shape[0]!=3840 or hit.shape!=(3840,18) or not torch.equal(group,group[:960].repeat(4)) or not torch.equal(
        torch.bincount(group[:960]),torch.full((4,),240,dtype=torch.long)):
        raise ValueError("Expected repeated measurements of the 960 decision training packets")
    response=targets(hit,value,enabled)
    members=[]
    for fold in range(4):
        valid=group[:1920]!=fold
        split=lambda a:a.unflatten(0,(2,1920))[:,valid]
        m=d.r.paired_ridge(split(x),split(response),6.,False)
        train=split(x).flatten(0,1)
        support=((train-m[0])/m[1]).clamp(-3.,3.)
        members.append((m,support,split(response[:,36:]).flatten(0,1)))
    return members


def rank(values):
    v=values.unflatten(1,(3,6))
    positive=v[:,:,4:6]
    score=lambda z:z.mean(-1)-.5*z.std(-1)
    own=score(positive-v[:,:,2:4])
    added=score(positive-v[:,:,1:2])
    return score(positive)+.60*torch.minimum(own,added)


def joint(score):
    pick=score.flatten(1).argmax(1)
    return (pick//2)*6+4+pick%2


def choices(feat,legacy,members):
    predictions=d.r.estimate([model for model,_,_ in members],feat,False)
    soft,scaled,curved=predictions.split(18,1)
    neighbors=[]
    for model,x,y in members:
        z=((feat-model[0])/model[1]).clamp(-3.,3.)
        dist,ids=torch.cdist(z,x).topk(96,largest=False)
        logits=-(dist-dist[:,:1])/dist.std(1,keepdim=True).clamp_min(.15)
        neighbors.append((logits.softmax(1)[:,:,None]*y[ids]).sum(1))
    near=.5*torch.stack(neighbors,-1)+.5*curved
    if not all(bool(v.isfinite().all()) for v in (predictions,near)):
        raise ValueError("Nonfinite estimated gain")
    direct=curved.mean(-1)-.5*curved.std(-1)
    old=d.select(feat,legacy)[:,d.POLICIES.index(d.PRIMARY)]
    return torch.stack((old,*(joint(rank(v)) for v in (soft,scaled,curved,near)),
                        4+rank(curved)[:,0].argmax(1),direct.argmax(1)),1)


def count(side):
    return 6 if side=="wisig" else 2


@torch.no_grad()
def run(project,side,out):
    start=time.perf_counter()
    root=source(project)
    prior=read(root,side,"decision.pt")
    if (prior["seed"],prior["parent"],prior["fit"])!=(d.SEED,d.PARENT,960):
        raise ValueError("Unexpected prior action model")
    legacy=d.f.move_gate(dict(m=prior["models"]),"cuda")["m"]
    torch.manual_seed(SEED)
    probe=torch.randn(8,legacy[0][0].numel(),device="cuda")
    old=d.select(probe,legacy)
    if old.shape!=(8,5) or (old>=18).any():
        raise ValueError("Prior checkpoint no-query test failed")
    print(TAG+"_NO_QUERY_PASS",side,flush=True)
    train=read(root,side,"calculation.pt")
    if (train["seed"],train["parent"])!=(d.SEED,d.PARENT):
        raise ValueError("Incompatible decision data")
    frozen=fit(train["values"])
    d.q.compact.save(out/"margins.pt",dict(side=side,models=frozen,seed=SEED,parent=PARENT))
    members=[(tuple(q.cuda() for q in m),x.cuda(),y.cuda()) for m,x,y in frozen]
    print(TAG+"_FROZEN",side,flush=True)
    for i in range(count(side)):
        features=read(root,side,f"features-{i}.pt")["features"]
        if len(features)!=7 or not all(len(v)==450 for v in features):
            raise ValueError("Incomplete blind action features")
        picks=[choices(v.cuda(),legacy,members).cpu() for v in features]
        d.q.compact.save(out/f"choices-{i}.pt",dict(side=side,decisions=picks))
    d.q.dual.bench.write_json(out/"training.json",dict(side=side,parent=PARENT,seconds=time.perf_counter()-start))
    print(TAG+"_COMMITTED",side,flush=True)
    script=Path(__file__).with_name("pawr_split_launch.py")
    subprocess.run([sys.executable,"-u",str(script),"pawr_split_continuous_margins",str(project),
                    "score",side,str(project),str(out.parent)],check=True)
    print(TAG+"_U_COMPLETE",side,flush=True)


def report(panes,side):
    ctl,idx,hit,picks,enabled,use=(torch.stack(z) for z in zip(*panes,strict=True))
    left,right,pawr,previous,tangent=ctl.unbind(2)
    native=left if side=="wisig" else right
    guard=hit[:,:,0]
    cmp=d.a.compare
    take=lambda k:hit.gather(2,k[...,None]).squeeze(-1)
    legacy=take(picks[:,:,0])
    result={}
    for k,key in enumerate(POLICIES):
        choice=picks[:,:,k]
        base=choice//6*6
        shape=choice%6
        own=take(base+torch.tensor([0,1,0,0,1,1])[shape])
        other=take(base+torch.tensor([0,0,2,3,2,3])[shape])
        main=take(choice)
        learned=[cmp(main,torch.where(idx==j,other,own)) for j in (0,1)]
        result[key]=dict(count=int(main.sum()),native=cmp(main,native),pawr=cmp(main,pawr),legacy=cmp(main,legacy),
            previous=cmp(main,previous),tangent=cmp(main,tangent),guard=cmp(main,guard),
            only_self=cmp(main,own),only_other=cmp(main,other),dose=cmp(main,take(base)),
            learned=learned,exclusive=int((main&~own&~other&~take(base)).sum()),
            counts=torch.bincount(choice[use],minlength=18).tolist(),
            switched=int(((choice!=picks[:,:,0])&use).sum()),both=int(((shape>=4)&use).sum()))
    return dict(rows=native.numel(),physical=native.shape[1],native=int(native.sum()),pawr=int(pawr.sum()),
        guard=int(guard.sum()),previous=int(previous.sum()),tangent=int(tangent.sum()),legacy=int(legacy.sum()),
        writes=int(use.sum()),low=int((~enabled).sum()),variants=result)


def score(project,side,out):
    root=source(project)
    if not (out/"training.json").exists() or not all((out/f"choices-{i}.pt").is_file() for i in range(count(side))):
        raise ValueError("All decisions must precede scoring")
    panels=[]
    for i in range(count(side)):
        decisions=read(out.parent,side,f"choices-{i}.pt")["decisions"]
        flags=read(root,side,f"features-{i}.pt")["flags"]
        comparison=read(root,side,f"agreement-{i}.pt")["views"]
        rows=[(*scores,pick,*status) for scores,pick,status in zip(comparison,decisions,flags,strict=True)]
        views=dict(clean=rows[:1],disturbed=rows[1:],suburban=rows[1::2],urban=rows[2::2])
        for j in range(3):
            views[f"draw{j+1}"]=rows[1+2*j:3+2*j]
        panels.append(dict(group=i,results={k:report(parts,side) for k,parts in views.items()}))
    d.q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,gate_fit=960,seed=SEED,
        primary=PRIMARY,hold=[450]*count(side),draws=3,panels=panels,claim="Reused 2143 source agreement tables only."))
    print(TAG+"_SCORED",side,len(panels),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan","score"))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if args.phase=="scan":
        if any(out.glob("*.pt")) or any(out.glob("*.json")):
            raise FileExistsError("Existing margin learner outputs")
        run(args.project,args.side,out)
    else:
        if (out/"source-u.json").exists():
            raise FileExistsError("Already scored")
        score(args.project,args.side,out)
