import json
from pathlib import Path
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_corroborate_run as job
from experiments.pamf_phase2_practical.milkr.scalr_background import compete, estimate, profiles, standardized


def test_each_other_device_votes_once_and_never_self():
    y=np.arange(8)//2
    score=np.full((8,8),100.)
    score[0]=[7,6,8,2,1,5,9,3]
    records=(score,score*2,score*3)
    m,s=estimate(records,y,np.ones(4,bool))
    assert m[0,0]==pytest.approx(np.mean([8,5,9]))
    assert s[0,0]==pytest.approx(np.std([8,5,9]))
    q=standardized(tuple(r[:1] for r in records),4,(m,s))
    assert q.shape==(3,1,4)
    with pytest.raises(ValueError):
        estimate(records,y,np.arange(4)<2)
    with pytest.raises(ValueError):
        estimate(records,y[::-1],np.ones(4,bool))


def test_excluded_columns_and_new_support_are_separate():
    rng=np.random.default_rng(34)
    s=rng.uniform(size=(3,55,55))
    y=np.arange(55)//5
    first=profiles(s,y,11)
    t=s.copy()
    t[:,:,y>=6]+=1.5
    second=profiles(t,y,11)
    for tag in ('initial','before0','before1'):
        np.testing.assert_array_equal(first[tag],second[tag])
    for tag in ('full','after0','after1'):
        assert not np.array_equal(first[tag][0],second[tag][0])
    t=s.copy()
    t[:,:, (y%2==0)&(y<6)]+=3
    third=profiles(t,y,11)
    for tag in ('before0','after0'):
        np.testing.assert_array_equal(first[tag],third[tag])
    assert not np.array_equal(first['after1'][0],third['after1'][0])


def test_no_original_ejection_and_rescue_needs_agreement():
    s=np.zeros((4,16))
    s[:,0]=2.
    s[:,7]=2.05
    s[0,0]=2.1
    s[2,9]=1.7  # A close contest within the historical newcomers.
    s[3,0]=2.05
    z=np.zeros_like(s)
    z[0,10],z[1,0],z[2,9],z[3,10]=5,4,4,5
    v=compete(s,s,z,z,11)
    alt=compete(s,s,z,z,11,recover=False)
    assert v.argmax(1).tolist()==[0,0,9,0]
    assert alt.argmax(1).tolist()==[0,7,9,0]
    np.testing.assert_array_equal(v[[0,2,3]],alt[[0,2,3]])


def test_reject_change_of_enrollment_context():
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_background_20261230.json').read_text())
    job.check(cfg)
    for key in ('units','aligned','gate','memory_source','solver','arms'):
        with pytest.raises(ValueError):
            job.check(dict(cfg,**{key:'other'}))
