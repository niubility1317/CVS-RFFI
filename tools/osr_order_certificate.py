"""Retrospective upper certificates for monotone fusion. Only aggregate counts leave the scorer."""
from pathlib import Path
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, maximum_flow


STAGES=(6,11,16,26)
BASE=("locked_clipped","review_direct_out","review_direct_snapshot_selected")
ROUTES=tuple(range(183,200))
ROOT=Path("runs")
TRUTH=ROOT/"20261226-phase2-osr-continual-wisig-s2026092701-r02/private/truth.json"


def matched(edges):
    if not edges.size or not np.any(edges):
        return 0
    return int((maximum_bipartite_matching(csr_matrix(edges),perm_type="column")>=0).sum())


def capacity(edges,hits,bk,bh):
    """Upper bound on #rejected rows. Every 1 implies rejecting the corresponding column.

    The costs below are fixed rational multipliers of two budgets, not decision parameters.
    A cut induced by any feasible rejection costs at most 16*#accepted + a*bk + b*bh.
    Every feasible flow lower-bounds this cost. Use integer arithmetic throughout.
    """
    u,k=edges.shape
    assert hits.shape==(k,) and hits.dtype==bool and edges.dtype==bool
    hits_only=matched(edges[:,hits])
    any_known=matched(edges)
    blocked=(edges.sum(1)>bk)|(edges[:,hits].sum(1)>bh)
    forced=int(blocked.sum())
    upper=min(u-forced,u-max(0,hits_only-bh,any_known-bk))
    x,y=np.nonzero(edges[~blocked])
    n=u-forced
    if len(x):
        s,t=n+k,n+k+1
        a=np.r_[np.full(n,s),x,n+np.arange(k)]
        b=np.r_[np.arange(n),n+y,np.full(k,t)]
        payload=np.r_[np.full(n,16),np.full(len(x),16*n+1),np.zeros(k,int)]
        for w in (0,1,2,4,8,16,32,64):
            for v in (0,2,4,8,16,32,64,128,256):
                cost=w*bk+v*bh
                if w+v==0 or cost>=16*upper:
                    continue
                payload[-k:]=w+v*hits
                graph=csr_matrix((payload,(a,b)),shape=(t+1,t+1))
                flow=int(maximum_flow(graph,s,t).flow_value)
                upper=min(upper,(16*n+cost-flow)//16)
    free=int((~edges.any(1)).sum())
    assert 0<=free<=upper<=u-forced
    return dict(free=free,forced=forced,matched_hit=hits_only,matched_known=any_known,upper=upper)


def audit(scores,kind,groups):
    known=kind!=0
    hit=kind[known]==2
    u,k=int((~known).sum()),int(known.sum())
    edges=groups[~known,None]==groups[None,known]
    for z in scores:
        assert z.shape==kind.shape and np.isfinite(z).all()
        edges &= z[~known,None]>=z[None,known]
    out=capacity(edges,hit,k//10,k//50)
    return dict(K=k,U=u,H=int(hit.sum()),B_K=k//10,B_H=k//50,target=u-u//10,
                comparisons=int(edges.sum()),edges_hit=int(edges[:,hit].sum()),**out,
                upper_R=out["upper"]/u,shortfall=max(0,u-u//10-out["upper"]))


def matrices():
    yield "base",("base",)
    yield "direct",("direct",)
    yield "snapshot",("snapshot",)
    yield "three_rules",("base","direct","snapshot")
    for version in ROUTES:
        yield f"plus_{version}",("base",str(version))
    yield "frequency",("base","183","184","185","186")
    yield "amplifier",("base","187","188","189")
    yield "hidden",("base","190","191","192","193","194")
    yield "conditional",("base","195","196","197","198","199")
    yield "one_per_group",("base","185","189","194","199")
    yield "all",("base",*(str(v) for v in ROUTES))


def read_scores():
    # No truth-side input until every prediction file and aligned role has been checked.
    packs={}
    for v in ROUTES:
        run=ROOT/f"20261230-phase2-osr-aligned-wisig-s2026092701-r{v}"
        st=json.loads((run/"summary/status.json").read_text("utf8"))
        assert st["complete"] and st["predictions"]==4 and st["queries"]==1728 and st["development_only"]
        assert not st["costs"]["osr"]["truth_read"] and not st["costs"]["osr"]["query_fit"]
        body=st["primary"].removeprefix("locked_")
        for n in STAGES:
            with np.load(run/f"osr/pred-{n}.npz",allow_pickle=False) as f:
                ids,p,names=f["ids"],f["y"],f["names"]
                arms,score=f["arms"].tolist(),f["score"]
                assert arms==st["arms"] and score.shape==(1728,len(arms)) and len(names)==n
                assert np.isfinite(score).all() and np.all((p>=0)&(p<n))
                pack=packs.setdefault(n,(ids,p,names,st["capsule"],str(f["split"]),{}))
                assert all(np.array_equal(a,b) for a,b in zip(pack[:3],(ids,p,names),strict=True))
                assert pack[3:5]==(st["capsule"],str(f["split"]))
                for label,pre in (("PAGR",""),("DURA","dura_")):
                    z=pack[-1].setdefault(label,{})
                    for key,arm in zip(("base","direct","snapshot"),BASE,strict=True):
                        arr=score[:,arms.index(pre+arm)]
                        assert np.array_equal(z.setdefault(key,arr.copy()),arr)
                    z[str(v)]=score[:,arms.index(pre+body)].copy()
    return packs


def main():
    packs=read_scores()
    truth=json.loads(TRUTH.read_text("utf8"))["queries"]
    lookup={q["id"]:q["y"] for q in truth}
    output=[]
    for n,(ids,p,names,cap,sid,front) in packs.items():
        assert len(truth)==len(set(ids))==len(lookup)==1728 and set(lookup)==set(ids)
        y=np.array([lookup[i] for i in ids])
        assert np.array_equal(np.bincount(y),np.full(36,48))
        kind=(y<n).astype(int)+(y==p).astype(int)
        for label,z in front.items():
            for tag,keys in matrices():
                for group,g in (("pooled",p*0),("nominee",p)):
                    row=audit([z[key] for key in keys],kind,g)
                    output.append(dict(n=n,front=label,group=group,case=tag,axes="+".join(keys),**row))
    return output


if __name__=="__main__":
    print(json.dumps(main(),allow_nan=False))
