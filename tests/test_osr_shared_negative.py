import numpy as np
import pytest
from scipy.optimize import check_grad
from experiments.osr import shared_negative as sn


def test_uniform_tail_ties_and_block_independence():
    a = np.r_[np.zeros(288),np.arange(288),np.tile([1.,2.,3.],96)]
    w = sn.hard_weights(a).reshape(-1,288)
    np.testing.assert_allclose(w.sum(1),288)
    np.testing.assert_array_equal(w[0],1.)
    np.testing.assert_array_equal(w[1,:216],.5)
    np.testing.assert_array_equal(w[1,216:],2.5)
    np.testing.assert_array_equal(w[2,2::3],2.)


def test_omission_and_gradient():
    r = np.random.default_rng(123)
    z = r.normal(size=(12,6,5))
    y = np.arange(12)%6
    j = (y+1+np.arange(len(y))%5)%6
    pos = sn.exclude(z,j)
    idx = y-(j<y)
    np.testing.assert_allclose(pos[np.arange(len(y)),idx],z[np.arange(len(y)),y])
    neg = sn.exclude(z,y)
    z[np.arange(len(y)),y] = 99
    np.testing.assert_array_equal(sn.exclude(z,y),neg)
    fun = lambda t:sn.loss(t,pos,neg,idx,np.tile([.5,.5,.5,2.5],3))
    assert check_grad(lambda t:fun(t)[0],lambda t:fun(t)[1],r.normal(size=6))<2e-6


def test_crossday_trials_and_hidden_auxiliary_labels(monkeypatch):
    with pytest.raises(ValueError):
        sn.triples(np.zeros(1),np.zeros(1),[8],[1],[0])
    r,d,y,i = (a.ravel() for a in np.indices((4,3,6,24)))
    rx = np.array([1,3,4,6])[r]
    known = np.stack((rx,d+1,y,i),axis=-1)
    aux = known.copy()
    aux[:,2] = -1
    def audit(q,x):
        assert (q[:,0]==x[0,0,0]).all() and (q[:,1]!=x[0,0,1]).all()
        np.testing.assert_array_equal(x[:,0,2],np.arange(6))
        return np.broadcast_to(q[:,None,2:3],(len(q),6,1)),None
    monkeypatch.setattr(sn,'measurements',audit)
    z,oe,label,groups,mask = sn.triples(known,aux,rx,d+1,y)
    assert (oe==-1).all() and (z[:,0,0]==label).all()
    assert mask.sum()==3456 and np.all(np.bincount(label[mask])==576)
    np.testing.assert_array_equal(np.unique(groups,return_counts=True)[1],np.repeat(1728,4))
