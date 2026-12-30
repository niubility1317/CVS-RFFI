import numpy as np
import pytest
from experiments.osr.budget_risk import decision,designate,condition,condition_fit,ARMS


def test_no_held_record_as_reference_and_both_dates():
    y=np.repeat(np.arange(8,11),20)
    a,b=designate(y,0)
    assert len(a)==len(b)==30
    assert not set(a)&set(b)
    assert np.array_equal(a,designate(y,1)[1])
    assert np.array_equal(b,designate(y,1)[0])
    with pytest.raises(ValueError):
        designate(y[::-1],0)


def test_wrong_names_have_no_correctness_credit():
    p=np.zeros(4,dtype=int)
    a=np.ones(4,dtype=int)
    membership=np.array([.9,.9,.1,.6])
    names=np.array([[.98,.02],[.02,.98],[.99,.01],[.3,.7]])
    posterior=(membership,names,membership)
    s,part=decision([posterior,posterior],p,a,np.zeros(4))
    assert s.shape==(4,len(ARMS)) and np.allclose(part.sum(1),1.)
    assert np.array_equal(s[:,0]>=0,[True,False,False,False])
    assert np.array_equal(s[:,-1]>=0,[False,True,False,True])
    assert np.allclose(s[:,0],part[:,0]-part[:,2])


def test_probability_estimate_ignores_other_probes_and_permutation():
    rng=np.random.default_rng(0)
    x=rng.normal(size=(60,6,20))
    y=rng.integers(0,6,len(x))
    state=condition_fit(x,y)
    assert np.allclose(condition(x[:1],state),condition(x,state)[:1])
    assert np.allclose(condition(x[:,::-1],state),condition(x,state)[:,::-1])
