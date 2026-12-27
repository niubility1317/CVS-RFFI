"""Exhaustively compare paired order obligations with feasible acceptance sets."""
from itertools import combinations

import numpy as np
from tools.osr_rank_obligations import lower_bound


def test_ties_and_correct_acceptance_obligations():
    rng=np.random.default_rng(6717)
    for n,target in ((11,90),(21,95),(26,90),(50,95)):
        for m in (9,11,21,48):
            x=rng.integers(0,14,size=n)
            y=rng.integers(0,14,size=m)
            correct=rng.random(n)>.5
            row=lower_bound(x,correct,y,target)
            allowance=int(np.floor(m*(100-target)/100))
            cost=np.maximum(0,(x[:,None]<=y).sum(1)-allowance)
            candidates=[]
            for size in range(int(np.ceil(n*target/100)),n+1):
                for selected in combinations(range(n),size):
                    ix=list(selected)
                    if correct.sum()-correct[ix].sum()<=n*.02:
                        candidates.append((sum(cost[ix]),sum(cost[ix]>0)))
            assert min(candidates)==(row[9],row[8])
            assert (cost==0).sum()==row[4]
            assert ((cost==0)&correct).sum()==row[5]


def test_minimum_correct_count_can_exceed_target_acceptance():
    correct=np.ones(100,dtype=bool)
    row=lower_bound(np.r_[np.zeros(10),np.ones(90)],correct,np.zeros(10))
    # All ten bottom scores tie with every unknown. At most one tied
    # unknown may stay above each of the eight extra required known scores.
    assert row[6:10]==[90,98,8,72]
