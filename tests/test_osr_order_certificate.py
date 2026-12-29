"""Check certificates against all unknown subsets, including equality and tight budgets."""
from itertools import product
import numpy as np
from tools.osr_order_certificate import capacity, audit


def exact(edges,hits,bk,bh):
    best=0
    for a in product((False,True),repeat=len(edges)):
        needed=edges[np.array(a)].any(axis=0)
        if needed.sum()<=bk and needed[hits].sum()<=bh:
            best=max(best,sum(a))
    return best


def test_certificate_for_multivariate_scores_and_arbitrary_dependencies():
    rng=np.random.default_rng(61230)
    for i in range(65):
        x=rng.integers(4,size=(14,i%4+1))
        e=(x[:6,None]>=x[None,6:]).all(2) if i%2 else rng.random((6,8))<.3
        hit=rng.random(8)<.6
        k,h=i%7,i%4
        cert=capacity(e,hit,k,h)
        assert cert["free"]<=exact(e,hit,k,h)<=cert["upper"]<=6-cert["forced"]


def test_ties_and_group_restriction():
    y=np.r_[np.full(50,2),np.zeros(5)]
    g=np.r_[np.zeros(50),np.array([0,0,1,1,1])]
    x=np.ones(55)
    assert audit([x,x],y,g*0)["upper"]==0
    assert audit([x,x],y,g)["upper"]==3
    x[-5:]=0
    assert audit([x,x],y,g*0)["upper"]==5


def test_joint_rejections_can_exhaust_budget_without_individually_forced_errors():
    e=np.eye(10,dtype=bool)
    hit=np.arange(10)<8
    cert=capacity(e,hit,8,1)
    assert cert["forced"]==0 and cert["upper"]==3
