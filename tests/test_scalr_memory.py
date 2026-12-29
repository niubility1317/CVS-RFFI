import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_memory_run as run
from experiments.pamf_phase2_practical.milkr import scalr_memory as rule
from experiments.pamf_phase2_practical.scalr_registration import Registration
from experiments.pamf_phase2_practical.milkr.scalr_cohort import subset
from experiments.pamf_phase2_practical.scalr_dura_pair import scores as original_scores
from tests.test_milkr_adaptive_residual import example, fixed


def test_genuinely_disputed_arrivals_and_abstention(monkeypatch):
    s = np.zeros((6,16))
    s[:,8],s[:,12] = 1.,1.1
    s[2,12] = 1.4
    s[3,2] = 1.05
    s[4,12] = .9
    s[5,12] = 1.2
    d = s.copy()
    paired = d.copy()
    paired[[0,2,3,4,5],8] = 2.
    table = np.zeros((6,11))
    table[:,8] = 1.
    a = dict(i=np.arange(6))
    bag = NS(raw=NS(methods=[0,NS(names=np.arange(11)),2]),restored=NS())
    prev = NS(previous=NS(previous=NS(previous=NS(parent=NS(base=bag)))))
    model = rule.Memory(prev)
    monkeypatch.setattr(rule,'previous_scores',lambda bank,view:table[view['i']])
    v,count = model.evaluate(a,a,s,d,paired,d)
    assert count==2
    np.testing.assert_array_equal(v['memory'].argmax(1),[8,12,12,12,8,12])
    np.testing.assert_array_equal(v['mem_wide'].argmax(1),[8,12,12,12,8,8])
    np.testing.assert_array_equal(v['mem_direct'],d)
    for j in range(len(s)):
        one,_=model.evaluate(dict(i=np.array([j])),dict(i=np.array([j])),*[y[j:j+1] for y in (s,d,paired,d)])
        for k in v:
            np.testing.assert_allclose(one[k][0],v[k][j])
    assert s[0,8]==1. and s[0,12]==1.1


def test_previous_prefix_matches_original_without_current_support():
    rng = np.random.default_rng(31)
    f = dict(example(24,80), observed_iq=rng.normal(size=(80,2,256)))
    y = np.arange(80)//5
    names = [str(i) for i in range(16)]
    ids = np.arange(80).astype(str)
    bank = Registration.start(names[:6],subset(f,np.arange(30)),y[:30],ids[:30],
            fixed=dict(fixed(),ridge=.001),path='S0Q0',version='B',readout='neighbor')
    old = bank.append(names[6:11],subset(f,np.arange(30,55)),y[30:55],ids[30:55],version='A')
    updated = old.append(names[11:],subset(f,np.arange(55,80)),y[55:],ids[55:],version='C')
    q = dict(example(518,3),observed_iq=rng.normal(size=(3,2,256)))
    np.testing.assert_allclose(rule.previous_scores(updated,q),original_scores(old,q),atol=1.e-8)
    with pytest.raises(ValueError):
        rule.contest(np.zeros((1,16)),np.zeros((1,16)),np.zeros((1,16)),6)


def test_matched_parent_and_no_wrong_cache(tmp_path):
    cfg = json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_memory_20261230.json').read_text())
    run.check(cfg)
    for key in ('calibration','source_pair','prior_weight','units','osr','gate'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{key:'wrong'}))
    np.savez(tmp_path/'pred-20.npz',sid='wrong',names=np.arange(26),ids=np.arange(8))
    with pytest.raises(ValueError,match='Unmatched'):
        run.reference([tmp_path]*6,20,'C',np.arange(26),np.arange(8))
