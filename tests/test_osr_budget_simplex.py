import numpy as np
import pytest
from scipy.special import softmax
from experiments.osr import budget_simplex as m


def test_no_self_support_or_hidden_identity_in_negative():
    rng=np.random.default_rng(4)
    x=rng.normal(size=(100,100,16))
    a,y=m.training(x,5)
    x[np.arange(100),np.arange(100)]=1.e8
    b,target=m.training(x,5)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(y,target)
    assert (y==4).sum()==100 and np.all((y>=0)&(y<=4))
    x[:5,:20]=-1.e8
    c,_=m.training(x,5)
    np.testing.assert_array_equal(a[25:30],c[25:30])
    assert np.max(abs(c[:5]-a[:5]))>1.


def test_prior_independent_of_gallery_size_and_permutation():
    for n in (5,25):
        p=softmax(m.logits(np.zeros((1,n,2)),np.zeros(3)),axis=1)
        assert p[0,-1]==pytest.approx(.5)
        np.testing.assert_allclose(p[0,:-1],.5/n)
    x=np.random.default_rng(44).normal(size=(3,5,15,16))
    f=m.contrasts(m.pool(x))
    order=[2,1,4,3,0]
    np.testing.assert_allclose(f[:,order],m.contrasts(m.pool(x[:,order])),atol=1.e-10)
    np.testing.assert_allclose(f[:1],m.contrasts(m.pool(x[:1])),atol=1.e-10)


def test_risk_disagreement_and_wrong_name():
    probs=np.broadcast_to(np.array([.10,.80,.10]),(2,4,3)).copy()
    probs[0,0]=[.7,.1,.2]
    probs[0,1]=[.1,.1,.8]
    z,s=m.action(probs,np.array([0,0]),np.array([1,1]),np.array([-.1,0.]))
    assert z[0,0]==pytest.approx(np.tanh(-.05))
    assert z[1,0]==pytest.approx(0.) and z[1,2]>0 and z[1,3]<0 and z[1,-1]>0
    np.testing.assert_allclose(s[1],[.1,.8,.1])
    with pytest.raises(ValueError):
        m.action(probs,np.array([0,2]),np.array([0,0]),np.zeros(2))
