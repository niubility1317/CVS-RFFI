"""Truth-side capacity diagnostics on already frozen, bound decisions. No cutoffs are returned."""
import json
from pathlib import Path
import numpy as np

ROOT=Path("runs")
SOURCE=ROOT/"20261226-phase2-osr-continual-wisig-s2026092701-r02/private/truth.json"
STAGES=(6,11,16,26)


def capacities(score,kind,groups):
    """Exact maximum number of rejected unknowns with one free monotone gate per group.

    kind 0 = unregistered, 1 = known with wrong name, 2 = known with correct name.
    The budget tracks lost known and lost correct records. Whole score ties move together.
    """
    n=int((kind>0).sum())
    j,k=n//10,n//50
    best=np.full((j+1,k+1),-len(kind)-1,dtype=np.int32)
    best[0,0]=0
    ix=np.lexsort((score,groups))
    for part in np.split(ix,1+np.flatnonzero(np.diff(groups[ix]))):
        x,t=score[part],kind[part]
        ends=np.r_[x[1:]!=x[:-1],True]
        lost=(t>0).cumsum()[ends]
        true=(t==2).cumsum()[ends]
        unknown=(t==0).cumsum()[ends]
        choices={}
        for a,b,c in zip(lost,true,unknown,strict=True):
            if a>j or b>k:
                break
            if c:
                choices[int(a),int(b)]=int(c)
        updated=best.copy()
        for (a,b),c in choices.items():
            np.maximum(updated[a:,b:],best[:j+1-a,:k+1-b]+c,out=updated[a:,b:])
        best=updated
    return int(best.max())


def total_capacity(score,kind):
    ix=np.argsort(score)
    t=kind[ix]
    n=int((kind>0).sum())
    x=score[ix]
    ends=np.r_[x[1:]!=x[:-1],True]
    ok=ends&((t>0).cumsum()<=n//10)&((t==2).cumsum()<=n//50)
    return int((t==0).cumsum()[ok].max(initial=0))


def wins(positive,negative):
    if not len(positive):
        return None
    a=np.searchsorted(negative,positive,side="left")
    b=np.searchsorted(negative,positive,side="right")
    return float(np.mean(.5*(a+b))/len(negative))


def rank_cost(score,kind):
    """Minimum known-unknown comparisons that need to change, counting ties separately."""
    hit=np.sort(score[kind==2])
    wrong=np.sort(score[kind==1])
    neg=np.sort(score[kind==0])
    N,U,H=len(hit)+len(wrong),len(neg),len(hit)
    Kmin,Hmin=N-N//10,max(0,H-N//50)
    keep=max(Kmin,Hmin)
    required=hit[H-Hmin:]
    rest=np.sort(np.r_[hit[:H-Hmin],wrong])
    positive=np.r_[required,rest[len(rest)-(keep-Hmin):]]
    reject=neg[:U-U//10]
    strict=int((len(reject)-np.searchsorted(reject,positive,side="right")).sum())
    tied=int((np.searchsorted(reject,positive,side="right")-np.searchsorted(reject,positive,side="left")).sum())
    yes=score>=0
    hc=int((yes&(kind==2)).sum())
    wc=int((yes&(kind==1)).sum())
    fa=int((yes&(kind==0)).sum())
    return dict(known=N,unknown=U,hit=H,min_known=Kmin,min_correct=Hmin,min_wrong=max(0,Kmin-H),
        max_false=U//10,correct=hc,wrong=wc,false=fa,
        fixed_add=max(0,Kmin-hc-wc,Hmin-hc),fixed_remove=max(0,fa-U//10),
        auc=wins(score[kind>0],neg),auc_hit=wins(hit,neg),auc_wrong=wins(wrong,neg),
        floor_all=keep*len(reject)/(N*U),floor_hit=Hmin*len(reject)/(H*U) if H else None,
        floor_wrong=max(0,Kmin-H)*len(reject)/((N-H)*U) if N>H else None,
        strict=strict,tied=tied,rank_fraction=(strict+tied)/(N*U),pairs=N*U)


def sparse_capacity(score,kind,groups,weight):
    """Integer equivalent of equal TX mass. Keep only undominated budget states."""
    from bisect import bisect_left,bisect_right
    total=int(weight[kind>0].sum())
    limits=np.array([total//10,total//50])
    states=np.zeros((1,3),dtype=np.int64)
    ix=np.lexsort((score,groups))
    for part in np.split(ix,1+np.flatnonzero(np.diff(groups[ix]))):
        x,t=score[part],kind[part]
        counts=np.stack((t>0,t==2,t==0),axis=1)*weight[part,None]
        choices=counts.cumsum(0)[np.r_[x[1:]!=x[:-1],True]]
        valid=choices[(choices[:,:2]<=limits).all(1)]
        if not len(valid) or not valid[-1,2]:
            continue
        choices=np.vstack((np.zeros(3,dtype=np.int64),valid))
        choices=choices[np.r_[True,np.diff(choices[:,2])>0]]
        joint=(states[:,None,:]+choices[None]).reshape(-1,3)
        joint=joint[(joint[:,:2]<=limits).all(1)]
        seq=np.lexsort((-joint[:,2],joint[:,1],joint[:,0]))
        keys,values,keep=[],[],[]
        # Among rows with smaller/equal first cost, compare second cost and utility.
        for i in seq:
            _,h,u=joint[i]
            j=bisect_right(keys,h)
            if j and values[j-1]>=u:
                continue
            first=bisect_left(keys,h)
            stop=bisect_right(values,u)
            keys[first:stop]=[h]
            values[first:stop]=[u]
            keep.append(i)
        states=joint[keep]
    return int(states[:,2].max())


def top_mass(weights,amount,order):
    out=np.empty_like(weights)
    a=weights[order]
    out[order]=np.minimum(a,np.maximum(0,amount-(a.cumsum()-a)))
    return out


def macro_cost(score,kind,weight):
    """Relax packets to divisible mass for the ordering bound, keep cuts and counts exact."""
    known=kind>0
    hit=kind==2
    N,U,H=[int(weight[mask].sum()) for mask in (known,~known,hit)]
    Kmin,Hmin=N-N//10,max(0,H-N//50)
    keep=max(Kmin,Hmin)
    order=np.argsort(-score)
    must=top_mass(weight*hit,Hmin,order)
    pos=must+top_mass(weight*known-must,keep-Hmin,order)
    neg=top_mass(weight*(~known),U-U//10,order[::-1])
    asc=order[::-1]
    i=np.searchsorted(score[asc],score,side="left")
    j=np.searchsorted(score[asc],score,side="right")
    c=np.r_[0,np.cumsum(neg[asc])]
    strict=float((pos/N)@((c[-1]-c[j])/U))
    ties=float((pos/N)@((c[j]-c[i])/U))
    d=np.r_[0,np.cumsum((weight*~known)[asc])]
    credit=.5*(d[i]+d[j])/U
    def auc(mask):
        total=int(weight[mask].sum())
        return float((weight[mask]/total)@credit[mask]) if total else None
    yes=score>=0
    hc=int(weight[hit&yes].sum())
    wc=int(weight[(kind==1)&yes].sum())
    fa=int(weight[~known&yes].sum())
    return dict(B=H/N,C=(hc+wc)/N,A=hc/N,R=1.-fa/U,loss=(H-hc)/N,
        min_W=max(0,Kmin-H)/N,required_add=max(0,Kmin-hc-wc,Hmin-hc)/N,required_remove=max(0,fa-U//10)/U,
        auc=auc(known),auc_hit=auc(hit),auc_wrong=auc(kind==1),rank_fraction=strict+ties,
        floor_all=keep/N*((U-U//10)/U),floor_hit=Hmin/H*((U-U//10)/U) if H else None,
        floor_wrong=max(0,Kmin-H)/(N-H)*((U-U//10)/U) if N>H else None)


def diagnose(score,kind,p,day,labels):
    devices,idx,count=np.unique(labels,return_inverse=True,return_counts=True)
    unit=int(np.lcm.reduce(count))
    weight=unit//count[idx]
    assert unit>0 and np.all(weight*count[idx]==unit)
    U=int(weight[kind==0].sum())
    stats=macro_cost(score,kind,weight)
    equal=bool(np.all(weight==1))
    stats.update(known=int((kind>0).sum()),unknown=int((kind==0).sum()),hit=int((kind==2).sum()),
        correct=int(((score>=0)&(kind==2)).sum()),wrong=int(((score>=0)&(kind==1)).sum()),
        false=int(((score>=0)&(kind==0)).sum()),visible=len(devices),equal=equal)
    if equal:
        exact=rank_cost(score,kind)
        for key in ("auc","rank_fraction","floor_all"):
            assert abs(exact[key]-stats[key])<1.e-10
        stats.update(exact)
        base=total_capacity(score,kind)
        named=capacities(score,kind,p)
        dated=capacities(score,kind,p*2+day)
        stats.update(global_rejected=base,named_rejected=named,dated_rejected=dated,
                     gap_global=max(0,U-U//10-base),gap_named=max(0,U-U//10-named),gap_dated=max(0,U-U//10-dated))
    else:
        base,named,dated=[sparse_capacity(score,kind,g,weight) for g in (p*0,p,p*2+day)]
    assert 0<=base<=named<=dated<=U
    stats.update(global_R=base/U,named_R=named/U,dated_R=dated/U)
    return stats


def bound(run,stages):
    status=json.loads((run/"summary/status.json").read_text(encoding="utf8"))
    assert status["complete"] and status["predictions"]==4 and status["queries"]==1728
    assert status["development_only"] and not status["costs"]["osr"]["query_fit"]
    assert not status["costs"]["osr"]["truth_read"]
    keys=[status["primary"]]
    if not stages:
        keys=["locked_clipped","review_direct_out","review_direct_snapshot_selected",*keys]
    for n in STAGES:
        with np.load(run/f"osr/pred-{n}.npz",allow_pickle=False) as z:
            assert z["arms"].tolist()==status["arms"] and len(z["names"])==n
            p,ids,names=z["y"],z["ids"],z["names"]
            b=z["score"]
            assert b.shape==(1728,len(status["arms"])) and np.isfinite(b).all() and (p>=0).all() and (p<n).all()
            name=run.name[-4:]
            if n not in stages:
                stages[n]=(ids,names,p,{},status["capsule"],str(z["split"]))
            ref,tx,nom,rows,cap,sid=stages[n]
            assert np.array_equal(p,nom) and np.array_equal(ref,ids) and np.array_equal(names,tx)
            assert cap==status["capsule"] and sid==str(z["split"])
            for pre in ("","dura_"):
                base=pre+"locked_clipped"
                for arm in keys:
                    label=pre+arm
                    assert label not in rows
                    rows[label]=(name if arm==status["primary"] else "r181",b[:,status["arms"].index(label)].copy())
                assert np.array_equal(rows[base][1],b[:,status["arms"].index(base)])
    return stages


def main():
    stages={}
    for version in (183,184,185,186,187,188):
        run=ROOT/f"20261230-phase2-osr-aligned-wisig-s2026092701-r{version}"
        bound(run,stages)
    truth=json.loads(SOURCE.read_text(encoding="utf8"))["queries"]
    labels={q["id"]:q for q in truth}
    rows=[]
    for n,(ids,tx,p,methods,cap,sid) in stages.items():
        assert len(set(ids))==len(ids)==len(labels)==len(truth)==1728 and set(labels)==set(ids)
        day=np.unique([labels[v]["day"] for v in ids],return_inverse=True)[1]
        y=np.array([labels[v]["y"] for v in ids])
        scene=np.array([labels[v]["scene"] for v in ids])
        assert set(day)=={0,1} and len(set(scene))==6 and np.array_equal(np.bincount(y),np.full(36,48))
        kind=(y<n).astype(int)+(p==y).astype(int)
        for tag,mask in [("all",np.ones(len(y),bool))]+[(str(s),scene==s) for s in np.unique(scene)]:
            for arm,(source,s) in methods.items():
                costs=diagnose(s[mask],kind[mask],p[mask],day[mask],y[mask])
                rows.append(dict(stage=n,subset=tag,source=source,arm=arm,**costs))
    return rows


if __name__=="__main__":
    print(json.dumps(main(),allow_nan=False))
