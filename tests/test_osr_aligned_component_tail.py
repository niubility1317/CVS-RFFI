import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_component_tail as runner,component_tail_verifier as m
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_standardized_agreement_matches_exact_permutation_variance():
    from itertools import permutations
    r=np.random.default_rng(191)
    x=r.normal(size=(1,6,6))
    t=np.repeat(x,720,axis=0)
    t[:,:,2]=x[0,np.array(list(permutations(range(6)))),2]
    a,_=m.statistics(t)
    assert abs(a[:,0].mean())<1.e-12 and a[:,0].std()==pytest.approx(1.)
    e=np.exp(a[:,1])
    np.testing.assert_allclose(a[:,0],(e-1.)/e.std(),atol=1.e-10)
    assert m.statistics(np.ones_like(x))[0][0,0]==0.


def test_rank_ties_and_permutation_safe_p_to_e_conversion():
    ref=np.repeat(np.arange(25.)[:,None],m.WIDTH,axis=1)
    np.testing.assert_allclose(m.rank(ref[:1],ref),1.)
    assert m.rank(ref[-1:],ref)[0,0]==pytest.approx(2./26.)
    all_scores=np.concatenate((ref,ref[-1:]+1.))
    z=m.calibrated(all_scores,ref)
    assert (np.exp(z[:,[0,1,2,3,4,6]]).mean(0)<=1.).all()


def test_matched_single_record_and_r238_mean_control():
    rng=np.random.default_rng(800)
    ref=[]
    orig=[]
    old=prev=None
    for n in m.BIRTH:
        x=rng.normal(size=(9,n,6))
        calibration=m.normalizer(ref)
        old,a=m.step(x,calibration,old)
        prev,b=m.original.step(x,m.original.normalizer(orig),prev)
        np.testing.assert_allclose(old[:,:,5],prev[:,:,0],atol=1.e-10)
        if n<26:
            q=rng.normal(size=(50 if n==16 else 25,n,6))
            ref.append(m.statistics(q)[0])
            orig.append(m.original.evidence(q)[0])
        base=rng.normal(size=(9,n))
        y=m.fuse(base,old,a)
        result=m.verify_one(base[0,-1],x[0],calibration,name=n-1,names=list(range(n)),registered_at=n)
        assert result["margin"]==pytest.approx(y[0,-1,0])
    with pytest.raises(ValueError):
        m.step(x,calibration[:-1],None)
    cfg=json.loads(Path("configs/osr_aligned_239.json").read_text())
    check_config(cfg)
    assert scheme(cfg) is runner
