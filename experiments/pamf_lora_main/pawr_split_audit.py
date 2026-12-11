"""Counterfactual replay of the existing multi-candidate consistency policy."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import pawr_consistency_train as previous


model, study, prior, dual = previous.model, previous.study, previous.prior, previous.dual
CANDIDATES, PANELS, SCENES = model.ACTION_NAMES, previous.PANELS, previous.SCENES
BASE = ("native","fixed_pawr","parent")
CONTINUATION = "20261211-phase1-pawr-consistency-selector-lora-wisig-s2026121309-r01"
FOCUSED = "20261211-phase1-pawr-consistency-focused-lora-wisig-s2026121309-r01"
AUDIT = "20261211-phase1-pawr-ranking-adoption-audit-lora-wisig-s2026121341-r01"


def original(project,side,name):
    old=project/"runs"/CONTINUATION/side
    folder,ids,rx,day,_=study.panel(project,side,old,name)
    saved=dual.bench.load_npz(old/f"{name}-predictions.npz")
    if (str(saved["side"])!=side or str(saved["panel"])!=name or tuple(saved["views"])!=SCENES
            or tuple(saved["modes"])!=previous.NAMES
            or any(not np.array_equal(saved[k],v) for k,v in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
        raise ValueError("Expected the exact frozen multi-candidate evaluation panel")
    return old,folder,ids,rx,day,saved


def wave_view(folder, side, view, ids, rx, day):
    d=dual.bench.load_npz(folder/f"{view}.npz")
    if (str(d["scene"])!=view or str(d["side"])!=side or any(not np.array_equal(d[k],v)
            for k,v in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
        raise ValueError("Input IQ differs from its frozen panel manifest")
    return d["raw"]


@torch.no_grad()
def predict(project,side,out,name,batch):
    old,folder,ids,rx,day,trace=original(project,side,name)
    paths,parent=prior.source_parent(project,side)
    reader=dual.identity.reader(project,side)
    if name==PANELS[0]:
        study.smoke(paths,parent,reader,side)
    ranker,cut=previous.models(old,side)[2]
    cls=dual.identity.CLASSES_PER_SIDE[side]
    predictions=[]
    for j,view in enumerate(SCENES):
        waves=wave_view(folder,side,view,ids,rx,day)
        rows=[]
        for i in range(0,len(ids),batch):
            y=dual.io.arr_tensor(waves[i:i+batch],"cuda:0")
            c,_,x,p,_,ref=model.observe(y,paths,parent)
            v=model.merit(ranker(x,p),ref)
            top=prior.prev.route.minimum(-v,c)
            use=v.gather(1,top[:,None]).squeeze(1)>cut
            labels=study.classified(reader,c,batch,cls).argmax(2)
            rows.append(tuple(np.asarray(z.tolist(),dtype=dtype) for z,dtype in
                              ((labels.T,np.int16),(v.T,np.float32),(ref,np.int8),(top,np.int8),(use,bool))))
        labels,utility,ref,top,use=(np.concatenate(v,axis=-1) for v in zip(*rows,strict=True))
        end=np.arange(len(ids))
        original_label=trace["predictions"][j]
        old_ranked=len(previous.NAMES)-1
        unconstrained=labels[top,end]
        if (not np.array_equal(labels[ref,end],original_label[2])
                or not np.array_equal(labels[0 if side=="wisig" else 1],original_label[0])
                or not np.array_equal(unconstrained,original_label[-1])
                or not np.array_equal(use,trace["applied"][j,2])
                or not np.allclose(utility[top,end],trace["merit"][j,2],rtol=1e-5,atol=2e-6)
                or not np.array_equal(np.where(use,unconstrained,original_label[2]),original_label[old_ranked])):
            raise ValueError(f"Exact archived ranking and controls did not replay on {name}/{view}")
        predictions.append((labels,utility,ref,top,use))
        print("PAWR_SPLIT_COUNTERFACTUAL",side,name,view,flush=True)
    p,v,ref,top,use=(np.stack(a) for a in zip(*predictions,strict=True))
    dual.bench.save_npz(out/f"{name}-counterfactual.npz",side=side,panel=name,ids=ids,rx=rx,day=day,
        views=SCENES,modes=CANDIDATES,candidates=p,utility=v,anchor=ref,top=top,adopted=use)
    print("PAWR_SPLIT_COUNTERFACTUAL_FROZEN",side,name,flush=True)


def events(correct,v,anchor,top,adopted):
    keep=np.take_along_axis(correct,anchor[:,None,:],axis=1).squeeze(1)
    best=np.take_along_axis(correct,top[:,None,:],axis=1).squeeze(1)
    allowed=np.arange(correct.shape[1])[None,:,None]!=anchor[:,None,:]
    possible=correct&allowed
    repairable=possible.any(1)&~keep
    proper=repairable&best
    harm=keep&~best
    best_utility=np.where(possible,v,-np.inf).max(1)
    ahead=(allowed&(v>best_utility[:,None,:])).sum(1)
    return dict(
        parent_correct=keep, any_repair=repairable, no_candidate_repair=~keep&~repairable,
        missed_repair=repairable&~best, repair_top=proper,
        repair_vetoed=proper&~adopted, repair_adopted=proper&adopted,
        top_harm=harm, harm_with_safe_alternative=harm&possible.any(1),
        harm_adopted=harm&adopted, harm_vetoed=harm&~adopted,
        accepted=adopted, repair_tied_best=repairable&~best&(ahead==0),
        optimistic_top3=repairable&(ahead<3), optimistic_top5=repairable&(ahead<5))


def counts(event):
    result={}
    for k,v in event.items():
        result[k]=dict(total=int(v[1:].sum()),packets=int(v[1:].any(0).sum()),scenes=v.sum(1).tolist())
    return result


def score(project,side,out):
    frozen=[]
    for name in PANELS:
        _,_,ids,rx,day,old=original(project,side,name)
        z=dual.bench.load_npz(out/f"{name}-counterfactual.npz")
        c,v,a,k,u=(z[j] for j in ("candidates","utility","anchor","top","adopted"))
        if (str(z["side"])!=side or str(z["panel"])!=name or tuple(z["views"])!=SCENES
                or tuple(z["modes"])!=CANDIDATES or c.shape!=(7,len(CANDIDATES),len(ids)) or v.shape!=c.shape
                or a.shape!=(7,len(ids)) or k.shape!=a.shape or u.shape!=a.shape
                or c.min()<0 or c.max()>=dual.identity.CLASSES_PER_SIDE[side] or not np.isfinite(v).all()
                or a.min()<0 or a.max()>1 or k.min()<0 or k.max()>=len(CANDIDATES) or np.any(a==k)
                or not np.array_equal(np.take_along_axis(c,k[:,None,:],axis=1).squeeze(1),old["predictions"][:,-1])
                or not np.array_equal(u,old["applied"][:,2])
                or any(not np.array_equal(z[j],value) for j,value in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("Every exact frozen counterfactual must precede truth access")
        if frozen and np.intersect1d(ids,frozen[0][0]).size:
            raise ValueError("The two counterfactual panels must be physically disjoint")
        frozen.append((ids,rx,c,v,a,k,u,old["predictions"][:,:3]))
    result={}
    all_events=[]
    for name,(ids,rx,c,v,a,k,u,b) in zip(PANELS,frozen,strict=True):
        truth=dual.identity.source_truth(project,side,ids,rx)
        d=events(c==truth[None,None,:],v,a,k,u)
        all_events.append(d)
        refs=(b==truth[None,None,:]).sum(-1).T.tolist()
        result[name]=dict(events=counts(d),baselines=dict(zip(BASE,refs,strict=True)))
    combined=counts({key:np.concatenate([d[key] for d in all_events],axis=-1) for key in all_events[0]})
    for detail in (combined,*(d["events"] for d in result.values())):
        n={k:v["total"] for k,v in detail.items()}
        assert n["any_repair"]==n["missed_repair"]+n["repair_top"]
        assert n["repair_top"]==n["repair_vetoed"]+n["repair_adopted"]
        assert n["top_harm"]==n["harm_vetoed"]+n["harm_adopted"]
    dual.bench.write_json(out/"decomposition.json",dict(side=side,views=SCENES,panels=result,combined=combined))
    print("PAWR_SPLIT_COUNTERFACTUAL_TRUTH_LAST",side,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("predict","score"))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--panel",choices=PANELS)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    out=a.root/a.side
    if a.stage=="predict" and a.panel:
        predict(a.project,a.side,out,a.panel,a.batch)
    elif a.stage=="score":
        score(a.project,a.side,out)
    else:
        p.error("prediction requires a panel")


if __name__=="__main__":
    main()
