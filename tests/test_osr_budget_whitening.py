import numpy as np
import pytest

from experiments.osr.budget_whitening import Detector,KernelMap
from experiments.osr.budget_replay import reference_state
from experiments.pamf_phase2_practical.io import read,write


def test_dual_whitening_equals_direct_feature_space():
    rng=np.random.default_rng(6)
    x=rng.normal(size=(65,9))
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    g=x[:60]
    q=x[60:]
    w=KernelMap.fit(g@g.T,6,.5)
    actual=w.transform(q@g.T)
    mu=g.mean(0)
    m=(g-mu).reshape(6,10,9).mean(1)
    r=g-mu-m.repeat(10,axis=0)
    s=r.T@r
    ridge=.5*np.sum(s*s)/np.trace(s)
    P=np.linalg.inv(np.eye(9)+s/ridge)
    z=(q-mu)@P@m.T
    q2=np.sum(((q-mu)@P)*(q-mu),axis=1)
    r2=np.sum((m@P)*m,axis=1)
    assert np.allclose(actual[:,:,0],z/np.sqrt(q2[:,None]*r2))
    assert np.allclose(actual[:,:,1],z-r2*.5)
    assert np.allclose(actual[:,:,2],2*z-r2-q2[:,None])


def test_immutable_state_and_query_independence(tmp_path):
    rng=np.random.default_rng(17)
    def unit(x):
        return x/np.linalg.norm(x,axis=-1,keepdims=True)
    u=unit(rng.normal(size=(123,256))+1j*rng.normal(size=(123,256)))
    a=unit(rng.normal(size=(123,7,9)))
    bank=(u[:120],a[:120],-a[:120])
    d=Detector.fit('abcdef',tuple(range(120)),bank,'a')
    d.save(tmp_path/'bank.npz')
    with pytest.raises(ValueError):
        Detector.load(tmp_path/'bank.npz',d.names,d.ids,bank,'b')
    loaded=Detector.load(tmp_path/'bank.npz',d.names,d.ids,bank,'a')
    test=(u[120:],a[120:],-a[120:])
    s,z=d.score(test,np.ones((3,6)),np.zeros(3),space='a')
    t,w=loaded.score(tuple(v[1:2] for v in test),np.ones((1,6)),np.zeros(1),space='a')
    assert np.allclose(s[1],t[0]) and np.allclose(z[1],w[0])


def test_reject_incomplete_support_and_proposal_binding(tmp_path):
    c=read('configs/osr_budget_245.json')
    write(tmp_path/c['replay']/'osr/complete.json',dict(run='wrong'))
    with pytest.raises(ValueError):
        reference_state(c,tmp_path/c['run_id'])
