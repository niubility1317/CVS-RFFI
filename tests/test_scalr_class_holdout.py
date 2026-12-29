import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_arrival_run as run
from experiments.pamf_phase2_practical.milkr.scalr_class_holdout import (
    HeldOut,initial,PANEL,outer_folds,fit_ratio,route)
from tests.test_milkr_adaptive_residual import example


def test_held_out_device_and_scored_positive_excluded_from_entire_model():
    for n in (5,10,20):
        y=np.repeat(np.arange(n),5)
        ids=np.arange(len(y))[::-1].astype(str)
        counts=np.zeros((2,len(ids)),int)
        for tr,labels,te,truth in outer_folds(y,ids):
            assert not np.intersect1d(tr,te).size
            unseen=y[te[-1]]
            assert not (y[tr]==unseen).any()
            assert len(te)==n and truth[-1]==-1 and np.array_equal(truth[:-1],np.arange(n-1))
            np.testing.assert_array_equal(np.unique(y[tr])[labels],y[tr])
            np.testing.assert_array_equal(np.unique(y[tr])[truth[:-1]],y[te[:-1]])
            np.testing.assert_array_equal(np.bincount(labels),np.full(n-1,4))
            counts[0,te[:-1]]+=1
            counts[1,te[-1]]+=1
        assert np.all(counts[0]==n-1) and np.all(counts[1]==1)
    with pytest.raises(ValueError):
        list(outer_folds(y,['dup']*len(y)))


def test_equal_class_probabilities_and_conservative_gate():
    x=np.ones((30,4))
    hit=np.arange(len(x))<10
    negative=np.arange(len(x))>=20
    w,b=fit_ratio(x,hit,negative)
    np.testing.assert_allclose(x@w+b,np.log(.5),atol=1.e-4)
    a=np.tile(np.log([.6,.08,.08,.08,.08,.08]),(3,1))
    v=np.array([[1.,-3.],[1.,1.],[1.,2.]])
    z=np.array([-.65,-.2,.35])
    out=route(a,v,z)
    assert list(out.argmax(1))==[0,6,7]
    strict=route(a,v,z,strict=True)
    assert list(strict.argmax(1))==[0,0,7]
    np.testing.assert_allclose(np.diff(out[:,6:],axis=1),np.diff(v,axis=1))


def test_joint_old_prior_and_new_measure_are_isolated_and_loadable(tmp_path):
    f=Path(__file__).parents[1]/'configs/pamf_phase2_scalr_class_holdout_20261230.json'
    cfg=json.loads(f.read_text())
    run.check(cfg)
    for key in ('primary','old_support','solver','units','reference','gate','arms','seed'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{key:None}))
    iq=np.random.default_rng(52).normal(size=(28,2,256)).astype('f')
    data=[dict(example(j,28),observed_iq=iq) for j in (61,91)]
    def pair(a,b):
        return tuple({k:v[a:b] for k,v in d.items()} for d in data)
    state=HeldOut.append(None,tuple(map(str,range(11))),list(range(25)),'b',
                         np.repeat(np.arange(6,11),5),*pair(0,25))
    assert len(state.ids)==25
    a,b=pair(25,28)
    original=initial(a['teacher_probs'],b['teacher_probs'])
    result=state.evaluate(a,b)
    assert set(PANEL)==set(original)==set(result)
    np.testing.assert_array_equal(original['risk_direct'],original['cold_direct'])
    np.testing.assert_array_equal(original['risk_paired'],original['cold_paired'])
    for name in ('risk_paired','risk_tail','risk_strict','risk_peak'):
        assert np.isfinite(result[name]).all()
        for sl in (slice(6),slice(6,None)):
            np.testing.assert_array_equal(result[name][:,sl].argmax(1),result['cold_paired'][:,sl].argmax(1))
    state.save(tmp_path/'plan.npz')
    restored=HeldOut.load(tmp_path/'plan.npz','b')
    test=restored.predict_one(*pair(26,27))
    np.testing.assert_allclose(test['direct'],result['risk_direct'][1],atol=1.e-7)
    np.testing.assert_allclose(test['scores'],result['risk_paired'][1],atol=1.e-7)
    changed=state.evaluate(a,dict(b,z_id=-b['z_id'],teacher_probs=np.roll(b['teacher_probs'],2,axis=1)))
    np.testing.assert_allclose(changed['risk_direct'],result['risk_direct'])
