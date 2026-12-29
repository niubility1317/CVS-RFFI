"""Independent truth-side audit of a fixed proposal path under non-expanding per-name acceptance.

Run 'extract' from the project's remote root after R216 scoring. Only aggregate counts leave this
process. Run 'solve INPUT.json' on those counts. No result enters inference or calibration.
"""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np

NS=(6,11,16,26)
RUN=Path("runs/20261230-phase2-osr-aligned-wisig-s2026092701-r216")
TRUTH=Path("runs/20261226-phase2-osr-continual-wisig-s2026092701-r02/private/truth.json")
METHODS=("locked_clipped","locked_entry_guarded","locked_entry_paired","locked_entry_conditional")


def conflict_counts(y,p):
    """One node per (packet, nominee). Its roles across periods determine the whole constraint."""
    known=y[:,None]<np.asarray(NS)
    edges=Counter()
    count=np.bincount(y,minlength=36)
    for role,seq,packets in zip(known,p,count[y],strict=True):
        for name in set(seq):
            matches=seq==name
            if (role&matches).any() and (~role&matches).any():
                key="".join("K" if k else "U" if u else "." for k,u in zip(
                    role&matches,~role&matches,strict=True))
                edges[key+"/"+str(packets)]+=1
    return dict(sorted(edges.items()))


def audit(y,p,decisions):
    count=np.bincount(y,minlength=36)
    weight=1./count[y]
    known=y[:,None]<np.asarray(NS)
    hit=p==y[:,None]
    conflict=conflict_counts(y,p)
    entries=[]
    for j,n in enumerate(NS):
        k=known[:,j]
        q=int(k.sum())
        h=int(hit[:,j].sum())
        early=((p[:,:j]==p[:,j:j+1])&~known[:,:j]).any(1)&k
        assert not (early&hit[:,j]).any()
        assert int(early.sum())==sum(v for key,v in conflict.items() if key[j]=="K")
        born=k if not j else k&~known[:,j-1]
        entries.append(dict(n=n,known=q,unknown=len(y)-q,hit=h,wrong=q-h,
                      known_devices=int((count[:n]>0).sum()),unknown_devices=int((count[n:]>0).sum()),
                      B=float(weight[hit[:,j]].sum()/weight[k].sum()),
                      prior_unknown_same=int(early.sum()),new=int(born.sum()),
                      correct_at_enrollment=int((born&hit[:,j]).sum()),
                      correct_lifetime=int((born&hit[:,j:].all(1)).sum())))
    counts={}
    for arm,yes in decisions.items():
        row=[]
        for j in range(4):
            previous=(p[:,:j]==p[:,j:j+1])
            blocked=(previous&~yes[:,:j]).any(1)
            assert not (yes[:,j]&blocked).any(),arm
            early=(previous&~yes[:,:j]&~known[:,:j]).any(1)
            k,h=known[:,j],hit[:,j]
            row.append(dict(A=float(weight[yes[:,j]&h].sum()/weight[k].sum()),
                            W=float(weight[yes[:,j]&k&~h].sum()/weight[k].sum()),
                            FAR=float(weight[yes[:,j]&~k].sum()/weight[~k].sum()),
                            correct=int((yes[:,j]&h).sum()),wrong=int((yes[:,j]&k&~h).sum()),
                            unknown=int((yes[:,j]&~k).sum()),correct_locked=int((blocked&h).sum()),
                            known_locked=int((blocked&k).sum()),locked_while_unknown=int((early&k).sum())))
        counts[arm]=row
    return dict(stages=entries,patterns=conflict,decisions=counts)


def extract():
    status=json.loads((RUN/"summary/status.json").read_text(encoding="utf8"))
    assert status["complete"] and status["development_only"] and status["predictions"]==4
    assert not status["costs"]["osr"]["truth_read"] and not status["costs"]["osr"]["query_fit"]
    arms=[pre+k for pre in ("","dura_") for k in METHODS]
    choices=[]
    scores=[]
    for n in NS:
        with np.load(RUN/f"osr/pred-{n}.npz",allow_pickle=False) as f:
            if not choices:
                names,ids=f["names"],f["ids"]
            assert len(f["names"])==n and np.array_equal(f["names"][:len(names)],names)
            assert np.array_equal(f["ids"],ids) and f["arms"].tolist()==status["arms"]
            names=f["names"]
            assert ((f["y"]>=0)&(f["y"]<n)).all()
            choices.append(f["y"])
            scores.append(f["score"][:,[status["arms"].index(k) for k in arms]])
    scores=np.stack(scores,axis=1)
    assert len(set(ids))==len(ids)==1728 and np.isfinite(scores).all()
    p=np.stack(choices,axis=1)
    truth=json.loads(TRUTH.read_text(encoding="utf8"))["queries"]
    rows={v["id"]:v for v in truth}
    assert len(truth)==len(rows)==len(ids) and set(rows)==set(ids)
    y,day,scene=(np.asarray([rows[i][key] for i in ids]) for key in ("y","day","scene"))
    answer={}
    panels=[("all",y>=0)]+[(str(v),tag==v) for tag in (day,scene) for v in np.unique(tag)]
    for subset,use in panels:
        answer[subset]=audit(y[use],p[use],{k:scores[use,:,i]>=0 for i,k in enumerate(arms)})
    assert len(answer)==9
    return answer


def matrices(panel):
    kv=panel["patterns"]
    size=np.array(list(kv.values()),dtype=int)
    pos,neg=(np.asarray([[int(c==k) for c in key[:4]] for key in kv],dtype=int).reshape(-1,4).T
             for k in ("K","U"))
    count=np.array([int(k.split("/")[1]) for k in kv])
    limits=np.array([v[key] for key in ("known_devices","unknown_devices") for v in panel["stages"]])
    return size,pos,neg,np.vstack((-pos,neg))/count/limits[:,None]


def solve(panel,scenes=None):
    from scipy.optimize import Bounds,LinearConstraint,milp
    from scipy.linalg import block_diag
    size,pos,neg,M=matrices(panel)
    if scenes is not None:
        states=[matrices(q) for q in scenes]
        grouped=np.concatenate([s[0] for s in states])
        p,q=[np.hstack([s[j] for s in states]) for j in (1,2)]
        assert np.array_equal(p@grouped,pos@size) and np.array_equal(q@grouped,neg@size)
        size,pos,neg=grouped,p,q
        limits=np.array([v[key] for key in ("known","unknown") for v in panel["stages"]])
        M=np.vstack((np.vstack((-pos,neg))/limits[:,None],block_diag(*[s[3] for s in states])))
    # Counts of rejections of known packets and false accepts of unknown packets, normalized
    # by represented devices and packets per device, are a constant plus M times the choices.
    a=-np.minimum(M,0.)@size
    def optimize(level=None):
        if len(size)==0:
            return np.zeros(0,dtype=int)
        if level is not None:
            cost=neg.sum(0)
            constraints=LinearConstraint(M,-np.inf,1.-level-a)
            bounds=Bounds(0,size)
            integrality=np.ones(len(size))
        else:
            # Continuous last variable is the maximum error over all rows.
            cost=np.r_[np.zeros(len(size)),1.]
            constraints=LinearConstraint(np.column_stack((M,-np.ones(len(a)))),-np.inf,-a)
            bounds=Bounds(0,np.r_[size,1.])
            integrality=np.r_[np.ones(len(size)),0.]
        result=milp(c=cost,integrality=integrality,bounds=bounds,constraints=constraints,
                    options={"mip_rel_gap":0.})
        if result.status==2 and level is not None:
            return None
        if not result.success:
            raise RuntimeError(result.message)
        x=np.rint(result.x[:len(size)]).astype(int)
        assert np.all((x>=0)&(x<=size))
        if level is None:
            assert abs((a+M@x).max()-result.fun)<1.e-8
        else:
            assert (a+M@x).max()<=1.-level+1.e-8
        return x

    def record(x):
        if x is None:
            return None
        accepted=neg@x
        return dict(rejected_known=(pos@(size-x)).tolist(),accepted_unknown=accepted.tolist(),
                    min_rate=float(1.-(a+M@x).max()),false_events=int(accepted.sum()))
    best=record(optimize())
    return dict(ceiling=best["min_rate"],edge_count=int(size.sum()),optimum=best,
                p90=record(optimize(.9)),p95=record(optimize(.95)),no_false_misses=(pos@size).tolist(),
                full_accept_false=(neg@size).tolist(),no_false_C=(1.-a[:4]).tolist())


def solve_all(panels):
    results={k:solve(v) for k,v in panels.items()}
    scenes=[v for k,v in panels.items() if k.startswith("practical")]
    assert len(scenes)==6
    results["joint"]=solve(panels["all"],scenes)
    return results


if __name__=="__main__":
    if sys.argv[1:]==["extract"]:
        print(json.dumps(extract(),allow_nan=False))
    elif len(sys.argv)==3 and sys.argv[1]=="solve":
        panels=json.loads(Path(sys.argv[2]).read_text(encoding="utf8"))
        print(json.dumps(solve_all(panels),allow_nan=False))
    else:
        raise SystemExit("Specify extract or solve INPUT.json")
