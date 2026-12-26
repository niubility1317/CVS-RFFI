from dataclasses import replace
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_quality as m
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_uniform_limit_is_exact_and_unbalanced_rejected():
    v = m.loc.blocks(example(182,44))
    y = np.repeat(np.arange(11),4)
    g = m.loc.affinity(v,v)
    expected = m.loc.Local.fit(v,y,'joint')
    w,b = m.solve_weighted(g,y,np.ones(len(y)),True,True)
    np.testing.assert_allclose(w,expected.weight,atol=1e-9)
    np.testing.assert_allclose(b,expected.bias,atol=1e-9)
    with pytest.raises(ValueError):
        m.credibility(g[:,:-1,:-1],y[:-1],np.arange(43))


def test_stage_bound_and_single_record_replay(tmp_path):
    f = example(282,55)
    names = tuple(map(str,range(11)))
    y = np.repeat(np.arange(11),5)
    ids = np.array([f'r{i}' for i in range(len(y))])
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    b = m.loc.Step.register(names[:6],take(f,slice(0,30)),y[:30],ids[:30],'S0Q0','b',rule,[])
    c = m.loc.Step.register(names,take(f,slice(30,None)),y[30:],ids[30:],'S0Q0','c',rule,[b])
    state = m.Weights.fit(c)
    assert state.corr.shape==(5,) and np.all(np.abs(state.corr)<=1)
    assert np.unique(state.folds,return_counts=True)[1].tolist()==[4]*55
    path = tmp_path/'quality.npz'
    state.save(path)
    with pytest.raises(ValueError):
        m.Weights.load(path,replace(c,version='wrong'))
    p = m.pressure.Pressure.fit([b,c])
    q = example(553,7)
    values = m.infer([b,c],[None,(state,p)],q)[0]
    result = m.predict_one([b,c],[None,(m.Weights.load(path,c),p)],take(q,slice(0,1)))
    assert set(values)==set(m.NAMES)
    np.testing.assert_allclose(result['scores'],values['quality'][0],atol=1e-8)
    with pytest.raises(ValueError):
        m.predict_one([b,c],[None,(state,p)],q)


def test_published_matrix_includes_frozen_parent_rows():
    from pathlib import Path
    from experiments.pamf_phase2_practical.scalr_shared_run import arms
    configs = Path(__file__).resolve().parents[1]/'configs'
    def read(name):
        return json.loads((configs/f'pamf_phase2_scalr_{name}_20261226.json').read_text())
    parent = read('pressure')
    actual = read('quality')
    assert actual['previous_predictions']==parent['run_id']
    assert set(arms(actual))==set(arms(parent))|set(m.NAMES)
