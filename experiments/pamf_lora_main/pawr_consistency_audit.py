"""Audit frozen PAWR ranks before training the consistency-aware heads."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import pawr_consistency as model


old, study = model.previous, model.study
dual, prior, compact = study.dual, study.prior, study.compact
SCENES = study.SCENES
ORACLE_RUN = old.ORACLE_RUN
PARENT_RUN = "20261211-phase1-pawr-local-selector-lora-wisig-s2026121289-r01"
AUDIT_RUN = "20261211-phase1-pawr-consistency-audit-lora-wisig-s2026121301-r01"
PANELS = ("replay","fresh")
RATES = (.005,.01,.02,.05,.10,.20)
FIXED = ("consistency","component","edit_rms","legacy_risk","legacy_margin")
VOTE = ("legacy_risk_full","legacy_margin_full")


def models(project,side):
    source=project/"runs"/PARENT_RUN/side/"selector.pt"
    cfg=torch.load(source,map_location="cpu",weights_only=True)
    if (cfg["side"]!=side or cfg["parent"]!=study.PARENT or cfg["oracle"]!=ORACLE_RUN
            or cfg["steps"]!=old.STEPS or tuple(cfg["heads"])!=old.MODES):
        raise ValueError("Use the exact prior same-domain selector")
    nets=[]
    for mode in old.MODES:
        head=old.Score().cuda().eval().requires_grad_(False)
        head.load_state_dict(cfg["heads"][mode]["state"],strict=True)
        nets.append(head)
    return nets,cfg


def threshold_trace(values,utility,clean_n,cutoff):
    score,idx=values.max(1)
    events=utility.gather(1,idx[:,None]).squeeze(1)
    pwin=(utility[clean_n:]>0).any(1)
    ph=(utility[clean_n:]<0).any(1)
    total=dict(packets=len(events)-clean_n,any_gain=int(pwin.sum()),any_harm=int(ph.sum()),
               top_gain=int((events[clean_n:]>0).sum()),top_harm=int((events[clean_n:]<0).sum()),
               positive_top=int((score[clean_n:]>0).sum()),activated=int((score[clean_n:]>cutoff).sum()),
               max_score=float(score[clean_n:].max()),train_cutoff=cutoff)
    tiers={key:[] for key in ("positive_budget","positive_min_gain","positive_clean","without_positive_filter")}
    for value in torch.unique(score,sorted=True).tolist():
        use=score>=value
        n=int(use[clean_n:].sum())
        if n==0 or n>.10*(len(events)-clean_n):
            continue
        gain=int(((events[clean_n:]>0)&use[clean_n:]).sum())
        harm=int(((events[clean_n:]<0)&use[clean_n:]).sum())
        clean_harm=int(((events[:clean_n]<0)&use[:clean_n]).sum())
        row=dict(cut=value,n=n,gain=gain,harm=harm,clean_harm=clean_harm,utility=gain-1.25*harm)
        if value>0:
            tiers["positive_budget"].append(row)
            if gain>=2:
                tiers["positive_min_gain"].append(row)
                if not clean_harm:
                    tiers["positive_clean"].append(row)
        if gain>=2 and not clean_harm:
            tiers["without_positive_filter"].append(row)
    total["thresholds"]={k:dict(count=len(rows),best=max(rows,key=lambda r:(r["utility"],-r["n"]),default=None))
                         for k,rows in tiers.items()}
    return total


@torch.no_grad()
def calibration(project,side,out,batch):
    paths,parent=prior.source_parent(project,side)
    nets,cfg=models(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    bank,fit,hold=compact.source(project,side)
    if len(hold)!=120 or np.intersect1d(fit,hold).size:
        raise ValueError("Original held source-U required for calibration replay")
    f,events,_,_,ref=old.cache(project,side,paths,parent,teacher,bank,hold,batch)
    report={}
    for key,net in zip(old.MODES,nets,strict=True):
        score=torch.cat([old.utility(net(t.cuda().float()),i.cuda(),key=="margin_risk").cpu()
                         for t,i in zip(f.split(batch),ref.split(batch),strict=True)])
        cut,cal=prior.calibrate(score,events,len(hold),0)
        if cut!=cfg["heads"][key]["cutoff"]:
            raise ValueError("Exact original calibration threshold did not replay")
        report[key]=dict(threshold_trace(score,events,len(hold),cut),reproduction=cal)
    dual.bench.write_json(out/"calibration.json",report)
    print("PAWR_CONSISTENCY_CALIBRATION_REPLAYED",side,flush=True)


@torch.no_grad()
def predict(project,side,out,name,batch):
    paths,parent=prior.source_parent(project,side)
    nets,_=models(project,side)
    r=project/"runs"/ORACLE_RUN/side
    folder,ids,rx,day,_=study.panel(project,side,r,name)
    prior_ids,_,p,_=study.trace(project,side,r,name)
    assert np.array_equal(prior_ids,ids)
    scores,actions,refs=[],[],[]
    columns=np.asarray(old.COLUMNS,dtype=np.int64)+3
    for scene,view in enumerate(SCENES):
        trace=dual.bench.load_npz(folder/f"{view}.npz")
        if (str(trace["scene"])!=view or str(trace["side"])!=side or any(not np.array_equal(trace[k],v)
                for k,v in zip(("ids","rx","day"),(ids,rx,day),strict=True))):
            raise ValueError("Audit requires IQ of the frozen candidate matrix")
        rows=[]
        for i in range(0,len(ids),batch):
            y=dual.io.arr_tensor(trace["raw"][i:i+batch],"cuda:0")
            c,feat,_,_,physics,ref=model.observe(y,paths,parent)
            a,indices=model.diagnostic(y,c,physics,ref)
            legacy=[old.utility(h(feat),ref,k=="margin_risk") for k,h in zip(old.MODES,nets,strict=True)]
            rank=[s.gather(1,a[:,None]).squeeze(1) for s in legacy]
            choose=[prior.prev.route.minimum(-s,c) for s in legacy]
            best=[s.gather(1,n[:,None]).squeeze(1) for s,n in zip(legacy,choose,strict=True)]
            scores_b=torch.cat((indices,torch.stack(rank+best,1)),1)
            if not bool(scores_b.isfinite().all()):
                raise ValueError("Invalid delay/phase or original IQ score")
            rows.append((np.asarray(scores_b.T.tolist(),dtype=np.float32),
                         np.asarray(torch.stack((a,*choose),0).tolist(),dtype=np.int8),
                         np.asarray(ref.tolist(),dtype=np.int8)))
        s,k,ref=(np.concatenate(t,axis=-1) for t in zip(*rows,strict=True))
        labels=p[scene,columns]
        if not np.array_equal(p[scene,2],np.take_along_axis(labels,ref[None],axis=0)[0]):
            raise ValueError("IQ-selected reference differs from archived parent predictions")
        scores.append(s)
        actions.append(k)
        refs.append(ref)
        print("PAWR_CONSISTENCY_AUDITED",side,name,view,flush=True)
    dual.bench.save_npz(out/f"{name}-rank.npz",side=side,panel=name,ids=ids,rx=rx,day=day,views=SCENES,
                       scores=np.stack(scores),actions=np.stack(actions),reference=np.stack(refs),modes=(*FIXED,*VOTE))
    print("PAWR_CONSISTENCY_RANKS_FROZEN",side,name,flush=True)


def auc(scores,beneficial,adverse):
    a,b=scores[beneficial],scores[adverse]
    if not len(a) or not len(b):
        return None
    b=np.sort(b)
    lo=np.searchsorted(b,a,side="left")
    hi=np.searchsorted(b,a,side="right")
    return float((lo+hi).sum()/(2*len(a)*len(b)))


def coverage(score, selected, ref, rx):
    mask=np.ones_like(ref,dtype=bool)
    gain=selected & ~ref
    harm=ref & ~selected
    # Use a fixed view/physical-ID order for exact tied scores.
    k=np.argsort(-score.ravel(),kind="stable")
    result=dict(gain_pool=int(gain.sum()),harm_pool=int(harm.sum()),auc=auc(score,gain,harm),curve={})
    for rate in RATES:
        n=max(1,int(rate*ref.size))
        hit=np.zeros(score.shape,dtype=bool)
        hit.ravel()[k[:n]]=True
        corrected=np.where(hit,selected,ref)
        result["curve"][str(rate)]=dict(dual.packet.pair_summary(corrected,ref,mask,rx),edited=n,
             precision=float((hit&gain).sum()/n),harm_rate=float((hit&harm).sum()/n))
    return result


def score(project,side,out):
    r=project/"runs"/ORACLE_RUN/side
    frozen=[]
    for name in PANELS:
        _,ids,rx,day,_=study.panel(project,side,r,name)
        _,_,p,_=study.trace(project,side,r,name)
        z=dual.bench.load_npz(out/f"{name}-rank.npz")
        v,k,ref=z["scores"],z["actions"],z["reference"]
        if (str(z["side"])!=side or str(z["panel"])!=name or tuple(z["views"])!=SCENES
                or tuple(z["modes"])!=(*FIXED,*VOTE)
                or any(not np.array_equal(z[j],x) for j,x in zip(("ids","rx","day"),(ids,rx,day),strict=True))
                or v.shape!=(7,7,len(ids)) or k.shape!=(7,3,len(ids)) or ref.shape!=(7,len(ids))
                or not np.isfinite(v).all() or k.min()<0 or k.max()>=len(old.COLUMNS)
                or ref.min()<0 or ref.max()>1):
            raise ValueError("All frozen IQ rankings are required before truth access")
        if frozen and np.intersect1d(ids,frozen[0][0]).size:
            raise ValueError("Audit panel overlap")
        selected=np.take_along_axis(p[:,np.asarray(old.COLUMNS)+3],k,axis=1)
        b=p[:,2]
        frozen.append((ids,rx,v,selected,b,p))
    results={}
    for name,(ids,rx,v,k,base,p) in zip(PANELS,frozen,strict=True):
        truth=dual.identity.source_truth(project,side,ids,rx)
        ref=(base==truth[None,:])[1:]
        candidates=(k==truth[None,None,:])[1:]
        rankings={}
        for j,key in enumerate((*FIXED,*VOTE)):
            a=0 if j<len(FIXED) else j-len(FIXED)+1
            rankings[key]=coverage(v[1:,j],candidates[:,a],ref,rx)
        pooled=p[1:,np.asarray(old.COLUMNS)+3]==truth[None,None,:]
        result=dict(rankings=rankings,oracle_any_new=int((pooled.any(1)&~ref).sum()),
                    native=int((p[1:,0]==truth[None,:]).sum()),
                    pawr=int((p[1:,1]==truth[None,:]).sum()),parent=int(ref.sum()))
        results[name]=result
    dual.bench.write_json(out/"audit.json",dict(side=side,panels=results))
    print("PAWR_CONSISTENCY_AUDIT_TRUTH_LAST",side,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","predict","score"))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--panel",choices=PANELS)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    out=a.root/a.side
    if a.stage=="calibrate":
        calibration(a.project,a.side,out,a.batch)
    elif a.stage=="predict":
        predict(a.project,a.side,out,a.panel,a.batch)
    else:
        score(a.project,a.side,out)


if __name__=="__main__":
    main()
