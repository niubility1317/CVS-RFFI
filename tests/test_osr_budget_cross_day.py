import numpy as np
import pytest
from experiments.osr.budget_cross_day import cross_trials,Detector
from experiments.osr.budget_replay import method
from experiments.pamf_phase2_practical.io import read


def test_each_enrollment_trial_compares_only_to_another_day():
    n=6
    ix=np.arange(n*20)
    x=np.stack(np.broadcast_arrays(ix[:,None],ix[None]),axis=-1)
    for a,y in cross_trials(x,n):
        assert a.shape==(60,n,10,2)
        assert np.all((a[:,:,:,0]%20)//10!=(a[:,:,:,1]%20)//10)
        assert np.array_equal(a[:,0,0,0]//20,y)
        assert np.all(a[:,:,:,1]//20==np.arange(n)[None,:,None])
    cfg=read('configs/osr_budget_249.json')
    assert method(cfg).Detector is Detector
    with pytest.raises(ValueError):
        method(dict(cfg,dates=['2021_03_08']))


def test_cross_day_membership_is_independent_of_other_queries_and_current_proposal(tmp_path):
    rng=np.random.default_rng(300)
    def norm(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
    v=norm(rng.normal(size=(123,256))+1j*rng.normal(size=(123,256)))
    f=norm(rng.normal(size=(123,7,5)))
    bank=(v[:120],f[:120],f[:120])
    test=(v[120:],f[120:],f[120:])
    d=Detector.fit('abcdef',range(120),bank,'a')
    d.save(tmp_path/'d.npz')
    e=Detector.load(tmp_path/'d.npz',d.names,d.ids,bank,'a')
    a,_=d.score(test,np.ones((3,6)),np.zeros(3),space='a')
    s,_=e.score(tuple(x[:1] for x in test),np.zeros((1,6)),np.zeros(1),space='a')
    assert np.allclose(a[:1],s)
