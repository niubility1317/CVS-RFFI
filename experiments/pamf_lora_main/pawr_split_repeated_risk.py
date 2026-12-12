"""Learn repeat-robust reference quality while retaining both signed waveform contributions."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_tilt_replication as a

t,r,u,f,p,q,weak=a.t,a.r,a.u,a.f,a.p,a.q,a.weak
SEED=2026122113
TAG="PAWR_REPEATED_RISK"
PRIMARY="worst"
ROUTES=("blend","paired","mean","worst","bridge")
FIT_PARENT="20261212-phase1-pawr-conditional-response-lora-wisig-s2026122053-r01"


def fit(values):
    x,_,_,groups,hit,merit,_,_=values
    if x.shape[0]!=3840 or not torch.equal(groups,groups[:960].repeat(4)) or not torch.equal(
        torch.bincount(groups[:960]),torch.full((4,),240,dtype=torch.long)):
        raise ValueError("Training roles are not balanced repeated pairs")
    if hit.shape!=(3840,2,7) or merit.shape!=hit.shape or r.ACTIONS[2]!="complex":
        raise ValueError("Wrong action family")
    value=merit[:,:,2].unflatten(0,(2,1920))
    features=x.unflatten(0,(2,1920))
    result={}
    for label,target in (("mean",value.mean(0)),("worst",value.amin(0))):
        d=(target[:,0]-target[:,1])[None].expand(2,-1)
        members=[]
        for fold in range(4):
            valid=groups[:1920]!=fold
            members.append(r.paired_ridge(features[:,valid],d[:,valid],4.,True))
        result[label]=members
    return result


def routes(data,models,new):
    x=data["route_features"]
    paired=r.estimate(models["route"],x,True).mean(-1)
    before=data["old_score"]
    mean=r.estimate(new["mean"],x,True).mean(-1)
    robust=r.estimate(new["worst"],x,True).mean(-1)
    scores=torch.stack((.35*before+.65*paired,paired,mean,robust,.18*before+.82*robust),1)
    scores=torch.where(data["eligible"][:,None],scores,before[:,None])
    if not bool(scores.isfinite().all()):
        raise ValueError("Nonfinite reference evidence")
    return torch.stack([u.choose(data["pair"],s) for s in scores.unbind(1)],1)


def waveform(data,idx,frame,weights):
    ref=u.at(data["pair"],idx)
    pair=data["menu"][:,:,2]
    prior=u.at(pair,idx)
    z=t.n.proposals(data["t"],ref,frame[0][0],weights)
    other=u.at(z[:,1:3],1-idx)-z[:,0]
    first,donor,missing=t.orient(prior-ref,other)
    x,y=t.tilt(first,donor,-.25)
    # Guard, positive sign, negative sign, matched donor, both natural, both whole.
    left,right=t.tilt(first,donor,.25)
    out=torch.stack((prior,ref+(left+right),ref+(x+y),ref-donor.flatten(1),ref+x,ref+y,pair[:,0],pair[:,1]),1)
    valid=u.at(data["allow"],idx)
    peer=(t.rms(donor.flatten(1))>1e-8)&valid
    return prior,out,valid,peer,missing


def summaries(parts,side):
    results={}
    for k,name in enumerate(ROUTES):
        panes=[p[k] for p in parts]
        rec=a.report(panes,side)
        old=torch.stack([p[0][2][:,2] for p in parts])
        main=torch.stack([p[k][2][:,2] for p in parts])
        rec["against_blend"]=a.compare(main,old)
        rec["switches"]=sum(int((p[k][1]!=p[0][1]).sum()) for p in parts)
        results[name]=rec
    return results


@torch.no_grad()
def evaluate(project,side,bank,rows,index,stack,gate,parent,frame,previous,models,weights,reader,control,batch,new):
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panels=[]
    for view,signals in enumerate(a.draw_views(project,side,bank,rows,index)):
        if view==0:
            reference=torch.cat([reader(x.cuda()).argmax(1) for x in signals.split(batch)])
        chunks=[[] for _ in ROUTES]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            data=r.grid(y,stack,gate,parent,frame,previous)
            ids=routes(data,models,new)
            baseline=q.compact.forward(*control,y)
            pred=q.study.classified(reader,torch.cat((data["raw"],baseline[:,None]),1),batch,classes).argmax(2)
            enabled=data["eligible"]
            raw=reader(y[~enabled]).argmax(1) if bool((~enabled).any()) else None
            target=reference[i:i+len(y),None]
            def classify(idx,keep):
                ref={k:v[keep] for k,v in data.items() if k in ("pair","menu","t","allow")}
                prior,waves,use,peer,missing=waveform(ref,idx[keep],frame,weights)
                active=enabled[keep]
                ps=reader(prior).argmax(1)
                result=torch.empty(waves.shape[:2],device=y.device,dtype=pred.dtype)
                if bool(active.any()):
                    result[active]=q.study.classified(reader,waves[active],batch,classes).argmax(2)
                if bool((~active).any()):
                    if not bool(keep.all()):
                        raise ValueError("Low-disturbance references changed")
                    result[~active]=raw[:,None]
                base=torch.cat((pred[keep],ps[:,None]),1)
                return base==target[keep],idx[keep],result==target[keep],active,use,peer,missing
            # Evaluate the second endpoint once only for packets where at least one policy changes.
            first=ids[:,0]
            original=classify(first,torch.ones_like(first,dtype=torch.bool))
            differs=(ids!=first[:,None]).any(1)
            if bool(differs.any()):
                other=classify(1-first,differs)
            for k,idx in enumerate(ids.unbind(1)):
                pane=[v.clone() for v in original]
                changed=idx!=first
                if bool(changed.any()):
                    for cur,alt in zip(pane,other,strict=True):
                        cur[changed]=alt[changed[differs]]
                chunks[k].append(tuple(v.cpu() for v in pane))
        panels.append([t.n.j.pack(c) for c in chunks])
        print(TAG+"_VIEW",side,index,view,len(rows),flush=True)
    if len(panels)!=1+2*a.REPEATS:
        raise ValueError("Incomplete repeat schedule")
    cuts=dict(clean=panels[:1],disturbed=panels[1:],suburban=panels[1::2],urban=panels[2::2])
    for j in range(a.REPEATS):
        cuts[f"draw{j+1}"]=panels[1+2*j:3+2*j]
    return {name:summaries(parts,side) for name,parts in cuts.items()}


@torch.no_grad()
def run(project,side,out):
    started=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    u.smoke(side,stack,gate)
    frame=p.s.parent_models(project,side)
    weights=t.locked(project,side)
    parent=f.load_parent(project,side)
    previous=r.load_actions(project,side)
    models=p.comparator(project,side)
    y=torch.randn(3,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    _,_,_,w,_,_,_=t.predict(y,stack,gate,parent,frame,previous,models,weights)
    if w.shape[1]!=19 or t.FORMS[:3]!=a.KEYS[:3] or t.DIRECTIONS[:2]!=(.25,-.25):
        raise ValueError("Incompatible parent waveform layout")
    print(TAG+"_NO_QUERY_PASS",side,flush=True)
    fit_cache=torch.load(project/"runs"/FIT_PARENT/side/"fit.pt",map_location="cpu",weights_only=True)
    if fit_cache["side"]!=side or fit_cache["seed"]!=r.SEED or p.PARENT!=FIT_PARENT:
        raise ValueError("Wrong input contract")
    new=fit(fit_cache["values"])
    q.compact.save(out/"risk.pt",dict(side=side,parent=FIT_PARENT,seed=SEED,models=new))
    new=f.move_gate(new,"cuda")
    print(TAG+"_FROZEN",side,flush=True)
    groups=a.panels(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    batch=48 if side=="wisig" else 24
    summaries=[]
    for i,(bank,rows) in enumerate(groups):
        data=evaluate(project,side,bank,rows,i,stack,gate,parent,frame,previous,models,weights,reader,control,batch,new)
        summaries.append(dict(group=i,results=data))
        q.dual.bench.write_json(out/f"group-{i}.json",summaries[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=FIT_PARENT,gate_fit=960,seed=SEED,primary=PRIMARY,
        hold=[450]*len(groups),draws=a.REPEATS,panels=summaries,elapsed_seconds=time.perf_counter()-started,
        claim="Previously exposed 2103 U inputs. Paired reference follow-up only."))
    print(TAG+"_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing repeated-risk response outputs")
    run(args.project,args.side,out)
