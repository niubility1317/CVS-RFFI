import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_component_peak as runner,component_peak_verifier as m
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_shared_direction_rotation_named_permutation_and_constant_ties():
    rng=np.random.default_rng(571)
    x=rng.normal(size=(31,16,6))
    perm=rng.permutation(16)
    u,v=m.evidence(x)
    z=rng.normal(size=(31,1,6))+x[:,perm]*rng.uniform(.15,3.,size=(31,1,6))
    t,w=m.evidence(z)
    np.testing.assert_allclose(u,t,atol=1.e-10)
    np.testing.assert_allclose(v[:,perm],w,atol=1.e-10)
    zero=m.evidence(np.ones_like(z))[0]
    np.testing.assert_allclose(zero,0.,atol=1.e-10)
    x[:,:,2]=x[:,:,0]
    h,_=m.evidence(x)
    np.testing.assert_allclose(h[:,0],h[:,1],atol=1.e-10)
    np.testing.assert_allclose(h[:,5],0.,atol=1.e-10)


def test_inserting_common_strong_name_increases_the_angular_evidence():
    r=np.random.default_rng(77)
    z=r.normal(size=(50,26,6))
    before=m.evidence(z)[0][:,0]
    z[:,0,[0,2]]+=8.
    after=m.evidence(z)[0][:,0]
    assert np.mean(after)>np.mean(before)+1.


def test_matched_single_record_and_r238_mean_control():
    rng=np.random.default_rng(800)
    ref=[]
    orig=[]
    old=prev=None
    for n in m.BIRTH:
        x=rng.normal(size=(9,n,6))
        calibration=m.normalizer(ref)
        old,a=m.step(x,calibration,old)
        prev,b=m.base.step(x,m.base.normalizer(orig),prev)
        np.testing.assert_allclose(old[:,:,6],prev[:,:,0],atol=1.e-10)
        if n<26:
            q=rng.normal(size=(50 if n==16 else 25,n,6))
            ref.append(m.evidence(q)[0])
            orig.append(m.base.evidence(q)[0])
        base=rng.normal(size=(9,n))
        y=m.fuse(base,old,a)
        result=m.verify_one(base[0,-1],x[0],calibration,name=n-1,names=list(range(n)),registered_at=n)
        assert result["margin"]==pytest.approx(y[0,-1,0])
    with pytest.raises(ValueError):
        m.step(x,calibration[:-1],None)
    cfg=json.loads(Path("configs/osr_aligned_240.json").read_text())
    check_config(cfg)
    assert scheme(cfg) is runner
