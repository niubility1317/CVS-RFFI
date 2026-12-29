import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_pooled_run as run
from experiments.pamf_phase2_practical.milkr.scalr_head_response import (
    HeadResponse,codebook,log_match,within)
from tests.test_milkr_adaptive_residual import example,fixed


def test_fixed_prior_adjusted_by_arrivals_and_preserved_maxima():
    rng=np.random.default_rng(921)
    p=rng.dirichlet(np.ones(6),26)
    q=rng.dirichlet(np.ones(6),9)
    book=codebook(p)
    np.testing.assert_allclose(book.mean(0),1.)
    np.testing.assert_allclose(np.exp(log_match(q,book)).mean(1),1.)
    flat=codebook(p,flat=True)
    np.testing.assert_array_equal(flat[:6],np.eye(6)*6.)
    # Old scores depend on the new donor distribution but not old support head noise.
    z=p.copy()
    z[:6]=1./6
    np.testing.assert_array_equal(codebook(z),book)
    z[6:]=np.eye(6)[0]
    assert not np.allclose(codebook(z)[:6],book[:6])
    order=np.r_[np.arange(6),rng.permutation(np.arange(6,26))]
    np.testing.assert_allclose(codebook(p[order]),book[order])
    s=rng.normal(size=(9,26))
    s[0,[1,24]]=12.
    out=within(s,log_match(q,book))
    np.testing.assert_array_equal(s[0],out[0])
    for sl in (slice(None,6),slice(6,None)):
        np.testing.assert_array_equal(s[:,sl].max(1),out[:,sl].max(1))
    with pytest.raises(ValueError):
        codebook(2*p)


def test_prefix_only_no_cross_budget_no_query_fitting(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_head_response_20261230.json').read_text())
    run.check(cfg)
    for k in ('primary','budget_parent','reference','solver','gate'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{k:'bad'}))
    with pytest.raises(ValueError):
        run.check(dict(cfg,units=[dict(u,k=5) for u in cfg['units']]))
    with pytest.raises(ValueError):
        run.methods(5,cfg)
    iq=np.random.default_rng(919).normal(size=(30,2,256)).astype('f')
    bank=[dict(example(i,30),observed_iq=iq) for i in (67,92)]
    def take(start,stop):
        return tuple({k:v[start:stop] for k,v in f.items()} for f in bank)
    state=None
    splits=tuple(f'prefix{n}' for n in run.SESSIONS)
    start=0
    for sid,n in zip(splits,run.SESSIONS,strict=True):
        y=np.arange(start,n+6)
        pair=take(start,n+6)
        state=run.SharedBudget.extend(state,1,[f'T-{j}' for j in y],pair,y,y.astype(str),
                                      dict(fixed(),ridge=.001),sid)
        state.save_delta(tmp_path/f'support-{n}.npz',*pair)
        current=HeadResponse.prepare(state)
        assert len(current.restored)==n+6
        a,b=take(26,30)
        out=current.evaluate(a,b)
        assert set(out)==set(cfg['arms'])
        np.testing.assert_array_equal(out['pooled'].argmax(1)<6,out['response'].argmax(1)<6)
        with pytest.raises(ValueError):
            current.predict_one(a,b)
        loaded=HeadResponse.load(tmp_path,n,splits)
        packet=loaded.predict_one(*take(29,30))
        np.testing.assert_allclose(packet['scores'],out['response'][3],atol=1.e-8)
        np.testing.assert_allclose(packet['direct'],out['response_direct'][3],atol=1.e-8)
        perturbed=dict(b,teacher_probs=np.roll(b['teacher_probs'],2,axis=1))
        np.testing.assert_array_equal(current.evaluate(a,perturbed)['response_direct'],out['response_direct'])
        start=n+6
