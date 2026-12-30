import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_arrival_budget_run as run
from experiments.pamf_phase2_practical.milkr.scalr_arrival_budget import Arrivals
from experiments.pamf_phase2_practical.milkr.scalr_balanced_slots import (
    SLOTS, ARMS, Balanced, all_subsets)
from experiments.pamf_phase2_practical.scalr_pooled_score import score
from tests.test_milkr_adaptive_residual import example, fixed


def test_no_unknown_solver_or_truth_before_frozen(tmp_path):
    path=Path(__file__).parents[1]/'configs/pamf_phase2_scalr_balanced_slots_20261230.json'
    cfg=json.loads(path.read_text())
    run.check(cfg)
    for key in ('solver','units','gate','arms','primary','aligned','seed','budget_parent'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{key:None}))
    (tmp_path/'predictions_complete.json').write_text('{"status":"PREDICTING"}')
    with pytest.raises(ValueError,match='Only frozen'):
        score(cfg,{},tmp_path)


def test_all_device_pairs_and_exhaustive_subset_mean():
    m=np.zeros((6,10),int)
    for j,idx in enumerate(SLOTS):
        m[j,list(idx)]=1
    assert SLOTS[0]==tuple(range(5))
    assert (m.sum(1)==5).all() and (m.sum(0)==3).all()
    pairs=(m.T@m)[np.triu_indices(10,1)]
    assert (pairs==1).sum()==30 and (pairs==2).sum()==15
    rng=np.random.default_rng(615)
    x=rng.integers(-2,5,size=(3,11,50)).astype(float)
    k=np.r_[np.full(6,5),10,10]
    v=all_subsets(x,k)
    np.testing.assert_array_equal(v[...,:6],x[...,:30].reshape(3,11,6,5).max(-1))
    for t in (6,7):
        z=x[...,30+(t-6)*10:30+(t-5)*10]
        expected=np.mean([z[...,index].max(-1) for index in combinations(range(10),5)],axis=0)
        np.testing.assert_allclose(expected,v[...,t],atol=1.e-12)
    restored=np.concatenate([x[...,:30],x[...,30:40][...,::-1],x[...,40:]],axis=-1)
    np.testing.assert_allclose(all_subsets(restored,k),v,atol=1.e-12)
    with pytest.raises(ValueError):
        all_subsets(x,k[:-1])


def test_two_stages_and_reloaded_single_packet(tmp_path):
    rng=np.random.default_rng(61)
    iq=rng.normal(size=(52,2,256)).astype('f')
    features=[dict(example(k,len(iq)),observed_iq=iq) for k in (41,107)]
    def take(sl):
        return tuple({k:v[sl] for k,v in f.items()} for f in features)
    labels=tuple(f'device-{j}' for j in range(8))
    ids=np.array([f'obs-{j}' for j in range(50)])
    rule=dict(fixed(),ridge=.001)
    state=None
    for i,j,begin,end,k in [(0,6,0,30,5),(6,8,30,50,10)]:
        pair=take(slice(begin,end))
        state=Balanced.extend(state,labels[i:j],pair,np.repeat(np.arange(i,j),k),ids[begin:end],rule,str(j))
        state.save_delta(tmp_path/f'arrival-{j-6}.npz',*pair)
        q=take(slice(50,None))
        with pytest.raises(ValueError):
            state.predict_one(*q)
        v=state.evaluate(*q)
        assert set(v)==set(ARMS)
        ref=Arrivals.evaluate(state,*q)[0]
        for arm,prior in [('new_more','new_more'),('new_direct','new_direct'),('two_raw','raw'),('two_pagr','pagr')]:
            np.testing.assert_allclose(v[arm],ref[prior],atol=1.e-8)
        if not i:
            np.testing.assert_allclose(v['slot_paired'],v['new_more'],atol=1.e-8)
    for block,subset in zip((state.first,)+state.alternate,SLOTS,strict=True):
        assert block.ids[:30]==tuple(ids[:30])
        assert block.ids[30:]==tuple(ids[30:].reshape(2,10)[:,subset].ravel())
    restored=Balanced.load(tmp_path,2,['6','8'])
    q=take([51])
    out=restored.predict_one(*q)
    for k,arm in [('scores','slot_paired'),('direct','slot_direct'),('raw','raw'),('restored','pagr')]:
        np.testing.assert_allclose(out[k],v[arm][1],atol=1.e-8)
    modified=take([50])[1]
    modified['observed_iq']=q[0]['observed_iq']
    np.testing.assert_allclose(restored.predict_one(q[0],modified)['direct'],out['direct'],atol=1.e-8)
    assert len(set(restored.ids))==50
