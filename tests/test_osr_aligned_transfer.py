import json
from pathlib import Path

import numpy as np
import pytest
from experiments.osr.aligned_transfer import calibrate, design, score
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_same_aligned_sources():
    c=json.loads(Path("configs/osr_aligned_128.json").read_text())
    check_config(c)
    assert scheme(c).PRIMARY=="paired"
    for k in ('evidence_ref','classifier_ref','aligned_run','splits'):
        with pytest.raises(ValueError):
            check_config(dict(c,**{k:'legacy'}))


def test_time_and_claim_invariance():
    rng=np.random.default_rng(128)
    x=rng.normal(size=(6,6,5,8))
    x+=rng.normal(size=(6,6,1,8))
    def fit(x):
        a=x.reshape(6,30,-1)
        return calibrate(a@a.transpose(0,2,1))
    r=fit(x)
    order=[3,1,5,2,0,4]
    np.testing.assert_allclose(r,fit(x[:,order,::-1]),rtol=1e-8,atol=1e-8)
    z=rng.normal(size=(9,6,6))
    v=score(z,r)
    np.testing.assert_allclose(v[:,order],score(z[:,:,order],r),atol=1e-8)
    np.testing.assert_allclose(v[:1],score(z[:1],r),atol=1e-8)
    np.testing.assert_allclose(v[:,0,-1],v[:,:,2].max(1))


def test_within_record_cohort_excludes_claim():
    z=np.random.default_rng(5).normal(size=(2,6,7))
    a,b=design(z)
    np.testing.assert_allclose(a[:,:,0],z[:,0])
    np.testing.assert_allclose(b,design(z+np.arange(2)[:,None,None])[1],atol=1e-9)
    with pytest.raises(ValueError):
        design(z[:,:,:2])
    with pytest.raises(ValueError):
        calibrate(np.zeros((6,29,29)))
