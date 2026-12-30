import numpy as np
import pytest
from experiments.osr import budget_committee as m


def test_no_cross_network_matching_or_harmonic_phase_dependence():
    rng=np.random.default_rng(0)
    x=rng.normal(size=(5,4,4,3,160))+1j*rng.normal(size=(5,4,4,3,160))
    x=(x/np.linalg.norm(x,axis=4,keepdims=True)).astype('complex64')
    ref=m.similarities(x,x,'cpu')
    rot=x*np.exp(1j*np.array([0,1.,2.])[:,None])
    np.testing.assert_allclose(m.similarities(rot,x,'cpu'),ref,atol=2.e-6)
    changed=x.copy()
    changed[:,2]*=-1.
    norm=m.similarities(changed,x,'cpu')
    np.testing.assert_allclose(norm[:,:,[0,1,3]],ref[:,:,[0,1,3]],atol=1.e-6)
    with pytest.raises(ValueError):
        m.similarities(x,x[:,:2],'cpu')


def test_brier_suppression_and_independent_control():
    rng=np.random.default_rng(7)
    labels=np.tile([0,1],60).astype(bool)
    idx=np.repeat(np.arange(60),2)
    x=rng.normal(size=(len(idx),4))
    alpha,summary=m.shrink((x,x),labels,idx)
    assert alpha==0.
    prob=rng.uniform(size=(6,6))
    old,anchor,base=rng.normal(size=(3,6))
    scores=m.action(alpha,prob,old,anchor,base)
    np.testing.assert_array_equal(scores[:,0],old)
    np.testing.assert_array_equal(scores[:,-1],anchor)
    np.testing.assert_array_equal(scores[:,m.ARMS.index('field')],base)
