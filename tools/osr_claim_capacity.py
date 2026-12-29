"""Post-score capacity of scalar verification ordered by R88 claim, never output rules."""
import json
from pathlib import Path
import numpy as np

BASE=Path("runs")
RUN="20261229-phase2-osr-aligned-wisig-s2026092701-r"
TRUTH=BASE/"20261226-phase2-osr-continual-wisig-s2026092701-r02/private/truth.json"


def bounds(scores,y,p,n,group):
    """All integer budgets are 'at most'. Tied scores move together within a group."""
    known=y<n
    k=int(known.sum())
    limits=k//10,k//50
    dp=np.zeros((limits[0]+1,limits[1]+1),dtype=np.int32)
    for g in np.unique(group):
        mask=group==g
        costs={(0,0):0}
        for s in scores[mask].T:
            order=np.argsort(s,kind="stable")
            # Reject an increasing prefix. Never split a tie or record a threshold.
            end=np.r_[np.diff(s[order])!=0,True]
            a=known[mask][order].cumsum()[end]
            b=(y[mask]==p[mask])[order].cumsum()[end]
            c=(~known[mask])[order].cumsum()[end]
            ok=(a<=limits[0]) & (b<=limits[1])
            for r,t,v in zip(a[ok],b[ok],c[ok]):
                costs[r,t]=max(costs.get((r,t),0),v)
        nxt=dp.copy()
        for (r,t),v in costs.items():
            if v:
                np.maximum(nxt[r:,t:],dp[:dp.shape[0]-r,:dp.shape[1]-t]+v,out=nxt[r:,t:])
        dp=nxt
    return int(dp[-1,-1])


def main():
    read=lambda p:json.loads(p.read_text(encoding="utf8"))
    runs=range(126,132)
    stages=(6,11,16,26)
    frames={}
    for n in stages:
        with np.load(BASE/(RUN+"126")/f"practical/pred-{n}.npz",allow_pickle=False) as a:
            ids,names,p,sid=a["ids"],a["names"],a["y"],str(a["split"])
            assert str(a["arm"])=="neighbor" and np.all((p>=0)&(p<n))
            assert len(set(ids))==len(ids)==1728 and sid==f"osr-crop24-r97-k5-c{n}"
        values=[]
        for r in runs:
            root=BASE/(RUN+str(r))
            status=read(root/"summary/status.json")
            assert status["complete"] and status["queries"]==1728 and status["predictions"]==4
            with np.load(root/f"osr/pred-{n}.npz",allow_pickle=False) as z:
                assert str(z["split"])==sid and np.array_equal(z["ids"],ids)
                assert np.array_equal(z["names"],names) and np.isfinite(z["score"]).all()
                if r==127:
                    with np.load(root/f"osr/choices-{n}.npz",allow_pickle=False) as v:
                        assert np.array_equal(v["ids"],ids) and np.array_equal(v["names"],names)
                        assert np.array_equal(z["score"][:,5:],v["claims"][np.arange(len(p)),p])
                        assert np.array_equal(z["score"][:,:5],v["score"][:,:5])
                else:
                    assert np.array_equal(p,z["y"])
                values.append((r,z["arms"].tolist(),z["score"]))
        frames[n]=ids,names,p,values

    truth=read(TRUTH)
    ix={r["id"]:r for r in truth["queries"]}
    rows=[]
    for n,(ids,names,p,values) in frames.items():
        assert set(ids)==set(ix) and list(names)==truth["roster"][:n]
        y=np.array([ix[i]["y"] for i in ids])
        assert np.array_equal(np.bincount(y),np.full(36,48))
        _,d=np.unique([ix[i]["day"] for i in ids],return_inverse=True)
        assert len(np.unique(d))==2
        common=dict(n=n,known=48*n,unknown=48*(36-n),reject_limit=(48*n)//10,correct_limit=(48*n)//50)
        def record(label,score):
            one=bounds(score,y,p,n,np.zeros(len(y),int))
            by_name=bounds(score,y,p,n,p)
            by_day=bounds(score,y,p,n,p+n*d)
            assert 0<=one<=by_name<=by_day<=common["unknown"]
            rows.append(dict(**common,scope=label,columns=score.shape[1],global_count=one,
                             name_count=by_name,name_day_count=by_day,
                             min_fa_name_day=common["unknown"]-by_day))
        for r,arms,x in values:
            if r==131:
                for j,arm in enumerate(arms):
                    record(arm,x[:,j:j+1])
                record("R131_all",x)
        record("R126_to_R131",np.column_stack([x for _,_,x in values]))
    return rows


if __name__=="__main__":
    print(json.dumps(main(),allow_nan=False))
