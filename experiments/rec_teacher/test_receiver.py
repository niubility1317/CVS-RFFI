"""RX exclusion, physical replay association, numerical safety and deployment without query."""
from types import SimpleNamespace
import sys

import torch
from common import BATCHES, CYCLE, N, RUN, SIDE, VIEWS
from periodic import Field
from receiver import (ARMS, FITS, FOLDS, PARENTS, Portfolio, check_state, combine, members,
                      omission_summary, omitted, outputs)
from receiver_fit import keep_batch
from choice_jobs import matrix
from test_rec import reject


def run(folder,weight):
    torch.set_num_threads(3)
    torch.manual_seed(77)
    sys.path.insert(0,folder)
    import stable_echo
    from btl1_adaptive import packet
    from pagr_edit_balance import EditBalance,render
    stable_echo.bind()
    order=torch.randperm(120)
    ids=torch.arange(40)
    original=ids.repeat_interleave(3)*10+torch.arange(3).repeat(40)
    rx=ids%5
    tx=torch.where(ids<4,ids%2,-1)
    batch=[original[order],ids,order.argsort(),tx,rx,None,ids+100,ids+200]
    for arm in FITS:
        y,x,extra,which,counts,labeled=keep_batch(batch,arm)
        assert torch.equal(y.view(-1,3),10*x[:,None]+torch.arange(3))
        assert torch.equal(extra-100,x) and torch.equal(which-200,x)
        if arm in FOLDS:
            drop=omitted(arm)
            assert len(x)==32 and not (rx[x]==drop).any() and counts[drop]==labeled[drop]==0
            altered=[u.clone() if u is not None else None for u in batch]
            altered[0][(rx.repeat_interleave(3)[order]==drop)]=-1
            altered[1][rx==drop]=-1
            assert all(torch.equal(a,b) for a,b in zip(keep_batch(batch,arm),keep_batch(altered,arm)))
    assert CYCLE==8
    seen={a:[0 if j==omitted(a) else BATCHES[SIDE]*48 for j in range(5)] for a in FOLDS}
    d=dict(side=SIDE,run=RUN,arm="MEAN",cycle=CYCLE,parent=str(PARENTS[SIDE]/"final.pt"),
           fields=dict.fromkeys(FOLDS),physical_counts=seen,step=BATCHES[SIDE]*6)
    check_state(d,"MEAN")
    reject(lambda:check_state(dict(d,side="other"),"MEAN"))
    reject(lambda:check_state(dict(d,fields={"FULL":None}),"MEAN"))
    reject(lambda:check_state(dict(d,physical_counts=dict(seen,XA=[1]*5)),"MEAN"))
    stats={a:{v:dict(n=500,by_rx=[int(j==omitted(a)) for j in range(5)]) for v in VIEWS}
           for a in FITS}
    scores={a:dict(per_rx=[.01*int(j==omitted(a)) for j in range(5)]) for a in FITS}
    diag=omission_summary(scores,stats)
    assert abs(diag["held"]-.01)<1.e-9 and diag["seen"]==0 and diag["positive"]==5
    n=N[SIDE]
    old=EditBalance("PGT2",n).eval().requires_grad_(False)
    old.load_state_dict(torch.load(weight,weights_only=True,map_location="cpu"),strict=True)
    api=SimpleNamespace(gain=SimpleNamespace(packet=packet),render=render)
    y=torch.randn(2,n,dtype=torch.complex64)
    fields={a:Field("PEER").eval() for a in FITS}
    with torch.no_grad():
        for m in fields.values():
            m.head[-1].weight.normal_(0.,.01)
        port=Portfolio(api,old,fields)
        zs=port(y)[0]
        assert zs.shape==(2,len(ARMS)+4,n) and torch.isfinite(zs).all()
        torch.testing.assert_close(zs[:,0],old(y))
        for a,action in outputs().items():
            k=int(action(y,None)[0])
            one=Portfolio(api,old,{m:fields[m] for m in members(a)})
            result=one.single(a,y[:1])
            assert (result-zs[:1,k]).norm()/result.norm()<.002
        edits=torch.randn(2,5,n,dtype=torch.complex64)
        agg=combine(y,edits)
        for name in ("LOCAL","GLOBAL"):
            assert torch.all(agg[name].abs()<=agg["MEAN"].abs()+1.e-5)
            torch.testing.assert_close(agg[name],combine(y,edits.flip(1))[name])
    jobs=list(matrix())
    assert len(jobs)==27 and [j[2] for j in jobs if j[0]=="fit"]==list(FITS)
    assert all(j[3]==[f"merge-{SIDE}-ALL"] for j in jobs if j[0]=="score")
    print("PASS",SIDE,len(jobs),ARMS)


if __name__=="__main__":
    run(*sys.argv[1:])
