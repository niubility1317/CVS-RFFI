import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_arrival_budget_run as run
from experiments.pamf_phase2_practical.milkr.scalr_arrival_budget import Arrivals
from experiments.pamf_phase2_practical.milkr.scalr_joint_residual import (
    directions, block_indices, Joint, ARMS)
from experiments.pamf_phase2_practical.milkr.scalr_paired_metric import Metric
from experiments.pamf_phase2_practical.milkr.scalr_subband import normalize
from experiments.pamf_phase2_practical.scalr_pooled_score import score
from tests.test_milkr_adaptive_residual import example, fixed


def test_frozen_protocol_and_truth_barrier(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_joint_residual_20261230.json').read_text())
    run.check(cfg)
    for key in ('units','solver','primary','arms','aligned','gate','budget_parent','seed'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{key:None}))
    (tmp_path/'predictions_complete.json').write_text('{"status":"PREDICTING"}')
    with pytest.raises(ValueError,match='Only frozen'):
        score(cfg,{},tmp_path)


@pytest.mark.parametrize('n',[6,8])
def test_residual_and_prototype_against_feature_space(n):
    rng=np.random.default_rng(728)
    counts=np.where(np.arange(n)<6,5,10)
    y=np.repeat(np.arange(n),counts)
    v=rng.normal(size=(len(y)+6,13))
    v=v/np.linalg.norm(v,axis=1,keepdims=True)
    x,q=v[:-6],v[-6:]
    for j in (0,1):
        ix=block_indices(counts,j)
        assert len(set(ix))==5*n
        assert np.array_equal(ix[:30],np.arange(30))
        w,b=directions(x@x.T,counts,j)
        local=x[ix].reshape(n,5,-1)
        full=[x[y==i] for i in range(n)]
        origin=local.mean((0,1))
        if n==6:
            existing=Metric.fit(x@x.T,y,np.ones(len(x),bool))
            np.testing.assert_allclose(normalize(q@x.T@w[2]-b[2]),
                                       normalize(existing.evidence(q@x.T)),atol=1.e-9)
        for k,(donors,centers) in enumerate(((full,local),(local,full),(full,full))):
            scatter=4*sum(np.cov(group,rowvar=False,ddof=1) for group in donors)
            ridge=.1*np.trace(scatter)/(4*n)
            delta=np.array([row.mean(0) for row in centers])-origin
            z=ridge*np.linalg.solve(scatter+ridge*np.eye(x.shape[1]),delta.T)
            z/=np.sqrt((delta.T*z).sum(0))
            np.testing.assert_allclose(q@x.T@w[k]-b[k],(q-origin)@z,atol=1.e-9)


def test_registration_roundtrip_and_single_packet(tmp_path):
    rng=np.random.default_rng(658)
    iq=rng.normal(size=(53,2,256)).astype('f')
    feats=[dict(example(k,53),observed_iq=iq) for k in (71,129)]
    def take(sl):
        return tuple({k:v[sl] for k,v in f.items()} for f in feats)
    names=tuple(f'device-{j}' for j in range(8))
    ids=np.array([f'x-{j}' for j in range(50)])
    rule=dict(fixed(),ridge=.001)
    prev=None
    for start,end,lo,hi,k in [(0,30,0,6,5),(30,50,6,8,10)]:
        pair=take(slice(start,end))
        state=Joint.extend(prev,names[lo:hi],pair,np.repeat(np.arange(lo,hi),k),ids[start:end],rule,str(hi))
        state.save_delta(tmp_path/f'arrival-{hi-6}.npz',*pair)
        q=take(slice(50,53))
        with pytest.raises(ValueError):
            state.predict_one(*q)
        v=state.evaluate(*q)
        assert set(v)==set(ARMS)
        ref=Arrivals.evaluate(state,*q)[0]
        np.testing.assert_allclose(v['new_more'],ref['new_more'],atol=1.e-8)
        np.testing.assert_allclose(v['base'],state.first.evaluate(*q)['pooled'],atol=1.e-8)
        if not lo:
            np.testing.assert_allclose(v['joint_paired'],ref['new_more'],atol=1.e-8)
        prev=state
    q=take([51])
    restored=Joint.load(tmp_path,2,['6','8'])
    assert restored.ids==tuple(ids)
    one=restored.predict_one(*q)
    for key,arm in [('scores','joint_paired'),('direct','joint_direct'),('raw','raw'),('restored','pagr')]:
        np.testing.assert_allclose(one[key],v[arm][1],atol=1.e-8)
    change=take([52])[1]
    change['observed_iq']=q[0]['observed_iq']
    np.testing.assert_allclose(restored.predict_one(q[0],change)['direct'],one['direct'],atol=1.e-8)
    with pytest.raises(ValueError):
        Joint.load(tmp_path,2,['6','wrong'])
