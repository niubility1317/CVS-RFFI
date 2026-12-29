import json
from pathlib import Path
import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr.scalr_trust import Trust, press, evidence, combine
from experiments.pamf_phase2_practical import scalr_paired_handoff as api
from experiments.pamf_phase2_practical.scalr_registration import Registration
from tests.test_milkr_adaptive_residual import example, fixed
from experiments.pamf_phase2_practical import scalr_trust_run as run


def test_deleted_point_scores_equal_explicit_krr_and_ignore_label_order():
    rng = np.random.default_rng(212)
    x = rng.normal(size=(20,8))
    y = np.repeat([0,1,2,3,4],4)
    g = x@x.T
    logits, alpha = press(g,y)
    for i in range(len(y)):
        take = np.arange(len(y))!=i
        xx, t = x[take], np.eye(5)[y[take]]
        mean = xx.mean(0)
        xx = xx-mean
        coef = np.linalg.solve(xx.T@xx+alpha*np.eye(x.shape[1]), xx.T@(t-t.mean(0)))
        np.testing.assert_allclose(logits[i],(x[i]-mean)@coef+t.mean(0),atol=1.e-10)
    order = rng.permutation(len(y))
    assert evidence(g,y) == pytest.approx(evidence(g[order][:,order], (3*y[order]+1)%5))
    with pytest.raises(ValueError):
        press(np.ones_like(g),y)
    with pytest.raises(ValueError):
        press(g[:5,:5],y[:5])


def test_reliability_is_bounded_and_not_a_class_prior():
    direct, dual = np.array([-.5,.3]), np.array([.8,-.4])
    assert Trust(None,np.array([-2.,-1.]),8).weight == 1.
    weak = Trust(None,np.array([-1.,-2.]),8)
    assert 0 < weak.weight < .5
    result = combine(direct,dual,weak.weight)
    np.testing.assert_allclose(result,(1-weak.weight)*direct+weak.weight*dual)


def test_reliability_state_rejects_partial_donors_mismatched_prefix_and_query_batch(tmp_path):
    rng = np.random.default_rng(300)
    iq = rng.normal(size=(55,2,256))
    y = np.arange(len(iq))//5
    ids = np.arange(len(iq)).astype(str)
    names = [f"dev{x}" for x in range(11)]
    def data(a,b):
        return [{k:v[a:b] for k,v in dict(example(seed,55), observed_iq=iq).items()} for seed in (1,3)]
    rule = dict(fixed(),ridge=.001)
    banks = [Registration.start(names[:6],v,y[:30],ids[:30],fixed=rule,path=path,
                                  version=f'aligned/{path}/B',readout='neighbor')
             for path,v in zip(('S0Q0','PGT2_F'),data(0,30),strict=True)]
    pair = api.Dual.fit(*banks,False)
    tr = api.Transfer.fit(pair,False)
    old = Trust.fit(api.Continuity.fit(api.Steering.fit(tr)))
    with pytest.raises(ValueError,match='complete identity'):
        Trust.fit(old.previous, np.arange(30)>0)
    new = old.append(names[6:],*data(30,55),y[30:],ids[30:],'C')
    np.testing.assert_allclose(Trust.fit(new.previous,y<6).logits,old.logits)
    p = tmp_path/'trust.npz'
    new.save(p)
    with pytest.raises(ValueError):
        Trust.load(p,old.previous)
    restored = Trust.load(p,new.previous)
    with pytest.raises(ValueError):
        restored.predict_one(*data(1,3))
    a = restored.predict_one(*data(1,2))
    b = new.previous.predict_one(*data(1,2))
    np.testing.assert_allclose(a['scores'],combine(b['direct'],b['scores'],new.weight))
    assert a['margin'] >= 0 and a['paired_weight']==new.weight
    assert api.candidates(restored,*data(1,2))['arrival_start']==6


def test_no_unmatched_prefix_gate_or_source():
    cfg = json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_trust_20261230.json').read_text())
    run.check(cfg)
    for key in ('source_pair','aligned','gate','osr','prior','units'):
        with pytest.raises(ValueError):
            run.check(dict(cfg, **{key:'changed'}))
