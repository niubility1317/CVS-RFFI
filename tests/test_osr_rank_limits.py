from itertools import product,combinations
import numpy as np

from tools import osr_rank_limits as m


def brute_capacity(x,t,p):
    n=(t>0).sum()
    masks=[[np.zeros(len(t),bool)]+[(p==g)&(x<=v) for v in np.unique(x[p==g])] for g in np.unique(p)]
    result=0
    for choices in product(*masks):
        mask=np.any(choices,axis=0)
        if (t[mask]>0).sum()<=n//10 and (t[mask]==2).sum()<=n//50:
            result=max(result,(t[mask]==0).sum())
    return result


def test_grouped_capacity_across_ties():
    rng=np.random.default_rng(188)
    for n in (12,51,110):
        p=rng.integers(0,3,n+17)
        t=np.r_[rng.integers(1,3,n),np.zeros(17,int)]
        for width in (1,3,6):
            x=rng.integers(width,size=len(t))
            assert m.capacities(x,t,p)==brute_capacity(x,t,p)
            assert m.total_capacity(x,t)==brute_capacity(x,t,np.zeros_like(p))


def test_order_bound_respects_required_hits_and_tied_pairs():
    t=np.r_[np.full(9,2),1,np.zeros(11,int)]
    x=np.array([8,8,6,7,1,2,3,6,0,9, 9,1,0,0,-1,4,5,7,6,1,2],float)
    stats=m.rank_cost(x,t)
    assert stats["min_correct"]==9 and stats["max_false"]==1 and stats["min_known"]==9
    minimum=10**9
    for keep in combinations(range(10),9):
        if (t[list(keep)]==2).sum()<9:
            continue
        for rej in combinations(range(10,21),10):
            minimum=min(minimum,(x[list(keep),None]<=x[list(rej)]).sum())
    assert stats["tied"]>0 and stats["strict"]+stats["tied"]==minimum
    assert abs(stats["auc"]-.5*(2*(x[:10,None]>x[10:])+(x[:10,None]==x[10:])).mean())<1.e-12


def test_decomposition_and_absent_wrong_group():
    t=np.r_[np.full(8,2),np.ones(2,int),np.zeros(10,int)]
    x=np.r_[np.ones(7),-1.,-1.,-1.,np.full(6,1.),np.full(4,-1.)]
    r=m.rank_cost(x,t)
    assert r["fixed_add"]==2 and r["fixed_remove"]==5 and r["min_wrong"]==1
    assert abs(r["auc"]-.8*r["auc_hit"]-.2*r["auc_wrong"])<1.e-12
    pure=m.rank_cost(x,np.where(t==1,2,t))
    assert pure["auc_wrong"] is None and pure["floor_wrong"] is None


def test_sparse_tx_balance_agrees_with_expanded_exact_gates():
    rng=np.random.default_rng(188)
    for k in range(12):
        score=rng.integers(0,7,45)
        t=rng.integers(0,3,len(score))
        g=rng.integers(0,3,len(score))
        w=rng.integers(1,6,len(score))
        a,b,c=(np.repeat(v,w) for v in (score,t,g))
        assert m.sparse_capacity(score,t,g,w)==brute_capacity(a,b,c)
        result=m.macro_cost(score,t,w)
        ref=m.rank_cost(a,b)
        for key in ("auc","auc_hit","auc_wrong","rank_fraction","floor_all","floor_hit","floor_wrong"):
            assert abs(result[key]-ref[key])<1.e-10
