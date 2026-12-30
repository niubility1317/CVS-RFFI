import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_arrival_budget_run as run
from experiments.pamf_phase2_practical.milkr.scalr_arrival_budget import (
    Arrivals, Panel, ARMS, peak)
from experiments.pamf_phase2_practical.scalr_pooled_score import score
from tests.test_milkr_adaptive_residual import example,fixed


def test_episode_and_score_barrier(tmp_path):
    file=Path(__file__).parents[1]/'configs/pamf_phase2_scalr_arrival_budget_20261230.json'
    cfg=json.loads(file.read_text())
    run.check(cfg)
    for k in ('units','reference','sessions','arms','aligned','primary','gate','budget_parent','seed'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{k:None}))
    (tmp_path/'predictions_complete.json').write_text('{"status":"PREDICTING"}')
    with pytest.raises(ValueError,match='Only frozen'):
        score(cfg,{},tmp_path)


def test_equal_mass_for_unequal_devices():
    s=np.arange(40.).reshape(2,20)
    expected=np.stack((s[:,4],(s[:,9]+s[:,14])/2,s[:,19]),axis=1)
    np.testing.assert_array_equal(peak(s,np.array([5,10,5])),expected)
    with pytest.raises(ValueError):
        peak(s,np.array([5,5,5]))


def test_new_only_state_excludes_extra_originals_and_uses_current_packet(tmp_path):
    rng=np.random.default_rng(1170)
    iq=rng.normal(size=(83,2,256)).astype('f')
    feat=[dict(example(seed,len(iq)),observed_iq=iq) for seed in (123,425)]
    def batch(take):
        return tuple({k:v[take] for k,v in f.items()} for f in feat)
    names=tuple(f'name-{i}' for i in range(8))
    ids=np.array([f'slot-{i}' for i in range(80)])
    rule=dict(fixed(),ridge=.001)
    frozen=None
    for lo,hi in [(0,6),(6,8)]:
        ix=slice(10*lo,10*hi)
        frozen,pair=Panel.extend(frozen,names[lo:hi],batch(ix),np.repeat(np.arange(lo,hi),10),
                                 ids[ix],rule,str(hi))
        model=frozen.primary
        model.save_delta(tmp_path/f'arrival-{hi-6}.npz',*pair)
        q=batch(slice(80,83))
        values=frozen.evaluate(*q)
        assert set(values)==set(ARMS)
        if hi==6:
            np.testing.assert_allclose(values['new_more'],values['base'],atol=1e-8)
        assert model.ids[:30]==tuple(ids[:60].reshape(6,10)[:,:5].ravel())
        assert not set(ids[:60].reshape(6,10)[:,5:].ravel())&set(model.ids)
        with pytest.raises(ValueError):
            model.predict_one(*q)
        with pytest.raises(ValueError):
            model.models[0].prefix_scores(*q)
        for j in [2,0]:
            single=model.predict_one(*batch([80+j]))
            for method,key in [('scores','new_more'),('direct','new_direct'),('raw','raw'),('restored','pagr')]:
                np.testing.assert_allclose(single[method],values[key][j],atol=1e-8,rtol=1e-8)
        raw=model.first.evaluate(*q)
        np.testing.assert_allclose(values['base'],raw['pooled'],atol=1e-8)
        if hi==8:
            assert model.ids[30:]==tuple(ids[60:])
            assert np.array_equal(frozen.donor.counts,np.full(hi,5))
            fresh=Arrivals.load(tmp_path,2,['6','8'])
            assert fresh.ids==model.ids
            np.testing.assert_allclose(fresh.evaluate(*q)[0]['new_more'],values['new_more'],atol=1e-8)
    with pytest.raises(ValueError):
        Arrivals.load(tmp_path,2,['6','mismatch'])
    with pytest.raises(ValueError):
        Arrivals.extend(None,names[:6],batch(slice(60)),np.arange(60)//10,ids[:60],rule,'6')
    with pytest.raises(ValueError):
        Arrivals.extend(model,('a','b','c'),batch(slice(30)),np.arange(30)//10+8,ids[:30],rule,'11')
