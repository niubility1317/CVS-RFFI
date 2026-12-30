from itertools import product
from pathlib import Path
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_arrival_run as run
from experiments.pamf_phase2_practical.milkr.scalr_response_rank import (
    ARMS, ResponseRank, familiarity, first_stage)
from tests.test_milkr_adaptive_residual import example


def test_exact_device_marginalization_with_ties():
    ref=np.array([[0.,.2,.3],[.1,.2,.2],[.2,.3,.2],[.1,.4,.7]])
    queries=np.array([.1,.2,.21,.8,-1.])
    weights=1/np.sqrt(np.arange(1,len(ref)+2))
    weights/=weights.mean()
    result=[]
    for v in queries:
        values=[]
        for x in product(*ref):
            low=sum(k>v for k in x)
            ties=sum(k==v for k in x)
            values.append(weights[low:low+ties+1].mean())
        result.append(np.log(np.mean(values)))
    np.testing.assert_allclose(familiarity(ref,queries),result,atol=1.e-12)
    np.testing.assert_allclose(familiarity(ref[::-1,::-1],queries),result,atol=1.e-12)
    np.testing.assert_allclose(familiarity(np.ones((20,5)),np.ones(1)),[0.],atol=1.e-12)
    for v in queries:
        np.testing.assert_allclose(familiarity(ref,np.array([v])),familiarity(ref,queries)[queries==v])


def test_only_new_support_and_reloaded_single_record(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_response_rank_20261230.json').read_text())
    run.check(cfg)
    for key,value in [('old_support',1),('gate','open'),('primary','rank_positive'),('units',[])]:
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{key:value}))
    iq=np.random.default_rng(79).normal(size=(28,2,256)).astype('f')
    features=[dict(example(j,28),observed_iq=iq) for j in (45,97)]
    def pair(i,j):
        return tuple({k:t[i:j] for k,t in f.items()} for f in features)
    names=tuple(map(str,range(11)))
    y=np.repeat(np.arange(6,11),5)
    state=ResponseRank.append(None,names,list(range(25)),'b',y,*pair(0,25))
    assert len(state.ids)==25
    a,b=pair(25,28)
    results=state.evaluate(a,b)
    assert set(results)==set(ARMS)==set(first_stage(a['teacher_probs'],b['teacher_probs']))
    for suffix in ('direct','paired','prior','features'):
        for region in (slice(0,6),slice(6,None)):
            np.testing.assert_array_equal(results['rank_'+suffix][:,region].argmax(1),
                                          results['risk_'+suffix][:,region].argmax(1))
    changed=state.evaluate(a,dict(b,teacher_probs=np.roll(b['teacher_probs'],2,axis=1)))
    np.testing.assert_array_equal(results['rank_direct'],changed['rank_direct'])
    file=tmp_path/'rank.npz'
    state.save(file)
    new=ResponseRank.load(file,'b')
    sample=new.predict_one(*pair(26,27))
    np.testing.assert_allclose(sample['scores'],results['rank_paired'][1],atol=1.e-7)
    np.testing.assert_allclose(sample['direct'],results['rank_direct'][1],atol=1.e-7)
    assert sample['old_support']==0
