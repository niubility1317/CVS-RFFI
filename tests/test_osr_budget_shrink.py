import numpy as np
import pytest
from experiments.osr import budget_shrink as m


def test_exact_minimax_including_crossover_and_no_gain():
    rng=np.random.default_rng(3)
    ts=np.linspace(0.,1.,4001)
    for _ in range(30):
        a=rng.uniform(.1,1.,size=2)
        b=rng.uniform(-.2,.8,size=2)
        t=m.worst_risk(a,b)
        f=lambda v:(a[:,None]*v**2-2*b[:,None]*v).max(0)
        assert f(t)[0]<=f(ts).min()+1.e-12
    assert m.worst_risk([1.,.2],[.1,-.1])==0.
    assert m.worst_risk([0.,0.],[0.,0.])==0.
    assert m.worst_risk([1.,2.],[.3,.4])==pytest.approx(.2)


def test_equal_estimates_are_neutral():
    x=np.linspace(-2.,2.,9)
    a=np.linspace(.1,.9,9)
    for t in (0.,.5,1.):
        np.testing.assert_array_equal(m.adjustment(x,a,a,t),np.tanh(x*.5))


def test_holdout_is_permutation_equivariant():
    rng=np.random.default_rng(14)
    x=rng.normal(size=(6,20,6,15))
    for j in range(6):
        x[j,:,j,0]+=1.
    w,_=m.reliability(x.reshape(120,6,15))
    idx=[0,2,4,3,1,5]
    perm=x[idx][:,:,idx].reshape(120,6,15)
    v,_=m.reliability(perm)
    np.testing.assert_allclose(w,v,atol=5.e-6)
