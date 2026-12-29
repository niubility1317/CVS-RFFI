import json
from pathlib import Path
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_corroborate_run as run
from experiments.pamf_phase2_practical.milkr.scalr_originals import refine_originals,variants


def test_old_names_can_be_corrected_without_adding_or_changing_arrival_winners():
    score=np.zeros((6,11))
    score[:,0],score[:,1],score[:,7]=2.,1.99,1.
    score[2:,7]=[2.,2.1,2.2,2.1]
    local=np.zeros_like(score)
    joint=np.zeros_like(score)
    local[:,1],joint[:,1]=1.,1.
    local[1,2]=2.
    joint[5,9]=1.1
    after=refine_originals(score,local,joint)
    inside=refine_originals(score,local,joint,width=0)
    assert after.argmax(1).tolist()==[1,0,0,1,7,7]
    assert inside.argmax(1).tolist()==[1,0,0,7,7,7]
    np.testing.assert_array_equal(inside.max(1),score.max(1))
    np.testing.assert_array_equal(after[:,6:],score[:,6:])
    np.testing.assert_array_equal(after[2],score[2])
    np.testing.assert_array_equal(after[0,:6],refine_originals(score[:1,:6],local[:1,:6],joint[:1,:6])[0])
    with pytest.raises(ValueError):
        refine_originals(score,local,joint[:,:6])


def test_named_evidence_uses_immutable_inputs_and_separate_direct():
    rng=np.random.default_rng(63)
    s,t,l,p,d=rng.normal(size=(5,44,26))
    old=s.copy()
    a=variants(s,t,l,p,d)
    b=variants(s,t,l,-p,d)
    np.testing.assert_array_equal(a['orig_direct'],b['orig_direct'])
    np.testing.assert_array_equal(s,old)
    for k,v in a.items():
        ref=t if k=='orig_direct' else s
        np.testing.assert_array_equal(v[:,6:],ref[:,6:])
        idx=ref.argmax(1)<6
        assert (v[idx].argmax(1)<6).all()


def test_require_historical_enrollment_source():
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_originals_20261230.json').read_text())
    run.check(cfg)
    for k in ('units','solver','alignment','gate','memory_source','primary'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{k:'different'}))
