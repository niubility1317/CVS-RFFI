import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_arrival_budget_run as run
from experiments.pamf_phase2_practical.milkr.scalr_anchored_rank import Anchored, ARMS, transport
from experiments.pamf_phase2_practical.r42_suite_worker import _decisions
from experiments.pamf_phase2_practical.scalr_pooled_score import score
from tests.test_milkr_adaptive_residual import example, fixed


def test_only_registered_inputs_and_frozen_truth(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_anchored_rank_20261230.json').read_text())
    run.check(cfg)
    for k in ('units','arms','primary','solver','gate','seed','budget_parent','aligned'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{k:None}))
    (tmp_path/'predictions_complete.json').write_text('{"status":"PREDICTING"}')
    with pytest.raises(ValueError,match='Only frozen'):
        score(cfg,{},tmp_path)


def test_preserve_every_incumbent_nomination_even_with_ties():
    rng=np.random.default_rng(66)
    x=rng.normal(size=(211,26))
    x[70:150]=np.round(x[70:150],1)
    x[0,3]=x[0,17]=8.
    x[1,8]=x[1,9]=8.
    e=rng.normal(size=x.shape)
    e[2]=0.
    names=[str(j) for j in rng.permutation(26)]
    result=transport(x,e,[(6,26)])
    np.testing.assert_array_equal(result[:3],x[:3])
    np.testing.assert_array_equal(result[:,:6],x[:,:6])
    np.testing.assert_array_equal(np.sort(result,axis=1),np.sort(x,axis=1))
    y,b=_decisions(x,names)
    label,old=_decisions(result,names)
    np.testing.assert_array_equal(old,b)
    np.testing.assert_array_equal(label<6,y<6)
    np.testing.assert_array_equal(label[y<6],y[y<6])
    np.testing.assert_array_equal(result[150:,6:].argmax(1),e[150:,6:].argmax(1))
    for region in [slice(0,6),slice(6,16),slice(16,26)]:
        grouped=transport(x,e,[(6,16),(16,26)])
        np.testing.assert_array_equal(np.sort(grouped[:,region],axis=1),np.sort(x[:,region],axis=1))
    with pytest.raises(ValueError):
        transport(x,e[:,:6],[(6,26)])


def test_single_record_state_and_corresponding_straight_path(tmp_path):
    rng=np.random.default_rng(89)
    iq=rng.normal(size=(52,2,256)).astype('f')
    features=tuple(dict(example(i,len(iq)),observed_iq=iq) for i in (44,77))
    def pair(sl):
        return tuple({k:t[sl] for k,t in f.items()} for f in features)
    names=tuple(f'x-{k}' for k in range(8))
    ids=np.array([f'r{k}' for k in range(50)])
    rule=dict(fixed(),ridge=.001)
    state=None
    for lo,hi,m,n,k in [(0,6,0,30,5),(6,8,30,50,10)]:
        p=pair(slice(m,n))
        state=Anchored.extend(state,names[lo:hi],p,np.repeat(np.arange(lo,hi),k),ids[m:n],rule,str(hi))
        state.save_delta(tmp_path/f'arrival-{hi-6}.npz',*p)
        q=pair(slice(50,52))
        values=state.evaluate(*q)
        assert set(values)==set(ARMS)
        with pytest.raises(ValueError):
            state.predict_one(*q)
        for a,b in [('keep_paired','new_more'),('keep_direct','new_direct')]:
            np.testing.assert_array_equal(values[a][:,:6],values[b][:,:6])
            np.testing.assert_array_equal(np.sort(values[a],axis=1),np.sort(values[b],axis=1))
        if lo==0:
            np.testing.assert_array_equal(values['keep_paired'],values['new_more'])
    restored=Anchored.load(tmp_path,2,['6','8'])
    iq1=pair([51])
    out=restored.predict_one(*iq1)
    for key,k in [('scores','keep_paired'),('direct','keep_direct'),('anchor_scores','new_more'),
                  ('evidence_scores','joint_paired'),('raw','raw'),('restored','pagr')]:
        np.testing.assert_allclose(out[key],values[k][1],atol=1.e-8,rtol=1.e-8)
    change=pair([50])[1]
    change['observed_iq']=iq1[0]['observed_iq']
    np.testing.assert_allclose(restored.predict_one(iq1[0],change)['direct'],out['direct'],atol=1.e-8)
