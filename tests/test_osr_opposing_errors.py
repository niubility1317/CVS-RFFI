import itertools
import numpy as np
from tools.osr_opposing_errors import capacities,audit


def brute(s,kind,g,k,h):
    best=0
    for labels in itertools.product((0,1),repeat=len(s)):
        r=np.asarray(labels,dtype=bool)
        if (r&(kind>0)).sum()>k or (r&(kind==2)).sum()>h:
            continue
        if np.any((g[:,None]==g)&(s[:,None]<=s)&~r[:,None]&r):
            continue
        best=max(best,int((r&(kind==0)).sum()))
    return best


def test_ties_and_two_global_constraints():
    rng=np.random.default_rng(100)
    for i in range(30):
        s=rng.integers(5,size=8)
        group=rng.integers(2,size=8)
        kind=rng.integers(3,size=8)
        assert capacities(s,kind,group,i%4,i%3)==brute(s,kind,group,i%4,i%3)


def test_perfect_reversal_and_equal_side_score():
    kind=np.r_[np.full(50,2),np.zeros(20)]
    base=np.where(kind, -1.,1.)
    p=np.arange(len(kind))%6
    r=audit(base,kind,kind,p)
    assert r["removed"]==20 and r["opposite_hit"]==1.
    q=audit(base,base*0.,kind,p)
    assert q["removed"]==0 and q["opposite_hit"]==.5 and q["cap"]==0.


def test_perfect_base_needs_no_changes():
    kind=np.r_[np.ones(50),np.zeros(20)]
    r=audit(kind-.5,np.ones(70),kind,np.zeros(70))
    assert r["cap"]==1. and r["opposite"] is None and not r["need_unknown"]
