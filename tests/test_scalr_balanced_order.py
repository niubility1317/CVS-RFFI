from pathlib import Path
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_balanced_run as run
from experiments.pamf_phase2_practical.milkr.scalr_balanced_order import (
    Balanced,ADDED,combine,schedules)
from experiments.pamf_phase2_practical.scalr_balance_score import auc,score


def test_registered_prefix_only_no_early_scoring(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_balanced_order_20261230.json').read_text())
    run.check(cfg)
    for k in ('units','source','reference','cached','aligned','osr','gate','arms','sessions','primary','seed'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{k:None}))
    (tmp_path/'predictions_complete.json').write_text('{"status":"PREDICTING"}')
    with pytest.raises(ValueError,match='Truth unavailable'):
        score(cfg,{},tmp_path)
    with pytest.raises(ValueError):
        schedules(8)


def test_rotation_exposure_restored_columns_and_scale():
    rng=np.random.default_rng(730)
    for n in (0,5,10,20):
        orders=schedules(n)
        assert len(orders)==max(1,n//5)
        assert np.all(orders[:,:6]==np.arange(6))
        for idx in range(6,6+n):
            pos=np.argmax(orders==idx,axis=1)
            assert np.array_equal(np.sort((pos-6)//5),np.arange(len(orders)))
        values=rng.normal(size=(7,n+6))
        z=np.stack([values[:,order][:,np.argsort(order)] for order in orders])
        results=combine(z,z)
        assert set(results)==set(ADDED)
        for x in results.values():
            np.testing.assert_array_equal(x.argmax(1),values.argmax(1))
        if n>5:
            with pytest.raises(ValueError):
                combine(z[:-1],z[:-1])
    p=rng.normal(size=(4,30,26))
    q=rng.normal(size=p.shape)
    ref=combine(p,q)
    shift=rng.normal(size=(4,30,1))
    factor=np.exp(shift)
    alt=combine(np.roll(p*factor+shift,1,axis=0),q)
    np.testing.assert_allclose(alt['order_mean'],ref['order_mean'],atol=1.e-10)
    np.testing.assert_allclose(alt['order_direct'],ref['order_direct'])
    np.testing.assert_array_equal(ref['order_within'].argmax(1)<6,p[0].argmax(1)<6)


def test_no_cross_packet_updates_or_changed_support():
    model=Balanced(tuple('abcdef'),tuple(map(str,range(30))),'split',())
    obs={'observed_iq':np.ones((1,2,256))}
    scores=np.arange(6,dtype=float)
    reference=dict(classes=model.names,scores=scores,direct=-scores,
                   coordinate_version='aligned/S0Q0/split/continuity101/trust102/stack103/memory104/originals117')
    out=model.predict_one(obs,obs,reference)
    assert out['winner']=='f' and np.all(out['order_std']==0.) and out['direct'].argmax()==0
    with pytest.raises(ValueError):
        model.predict_one(obs,obs,dict(reference,classes=model.names[::-1]))
    with pytest.raises(ValueError):
        model.predict_one(obs,obs,dict(reference,coordinate_version='aligned/S0Q0/other/originals117'))
    with pytest.raises(ValueError):
        model.predict_one(obs,{'observed_iq':-obs['observed_iq']},reference)
    with pytest.raises(ValueError):
        model.predict_one({'observed_iq':np.ones((2,2,256))},obs,reference)


def test_order_auc_ties_are_not_positive_signals():
    y=np.array([True,False,True])
    assert auc(y,np.ones(3))==50.
    assert auc(y,np.array([2.,1.,3.]))==100.
    assert auc(y,np.array([2.,2.,3.]))==75.
    assert auc(y[y],np.ones(2)) is None
