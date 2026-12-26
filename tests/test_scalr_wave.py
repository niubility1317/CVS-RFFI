from dataclasses import replace
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_wave as m
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_projectors_are_phase_invariant_and_psd():
    rng = np.random.default_rng(27)
    x = m.project(rng.normal(size=(18,2,256)))
    phase = np.exp(1j*rng.uniform(-np.pi,np.pi,size=(18,1)))
    g = m.kernels(x,x)
    np.testing.assert_allclose(m.kernels(x*phase,x),g,atol=1e-12)
    assert np.linalg.eigvalsh(g).min()>-1e-12
    with pytest.raises(ValueError):
        m.project(np.zeros((2,2,256)))


def test_held_identity_exclusion_only_affects_domain_metric():
    rng = np.random.default_rng(101)
    z = m.project(rng.normal(size=(55,2,256)))
    y = np.repeat(np.arange(11),5)
    g = m.kernels(z,z)
    coef,_ = m.fit_operators(g,y,m.HELD)
    # Old fold 0 estimates the metric only on identities 1, 3 and 5.
    omitted = (y%2==0)|(y>=6)
    means = np.eye(11)[y]/5
    for w in coef[:,1]:
        np.testing.assert_allclose(w[omitted],2*means[omitted],atol=1e-11)
    assert np.max(abs(coef[:,2,y>=6]-2*means[None,y>=6]))>1e-6


def test_replay_and_group_gap(tmp_path):
    f = example(282,55)
    names = tuple(map(str,range(11)))
    y = np.repeat(np.arange(11),5)
    ids = np.array([f'r{i}' for i in range(len(y))])
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    b = m.loc.Step.register(names[:6],take(f,slice(0,30)),y[:30],ids[:30],'S0Q0','b',rule,[])
    c = m.loc.Step.register(names,take(f,slice(30,None)),y[30:],ids[30:],'S0Q0','c',rule,[b])
    x = np.random.default_rng(52).normal(size=(62,2,256))
    first = m.Wave.append(b,x[:30],None)
    state = m.Wave.append(c,x[30:55],first)
    np.testing.assert_allclose(state.support,m.project(x[:55]))
    file = tmp_path/'wave-5.npz'
    state.save(file)
    with pytest.raises(ValueError):
        m.Wave.load(file,replace(c,version='other'))
    vote = m.pressure.votes.Committee.fit(c)
    correction = m.pressure.Pressure.fit([b,c])
    policies = [(first,None,None),(m.Wave.load(file,c),vote,correction)]
    q = dict(example(284,7),observed_iq=x[55:])
    scores = m.infer([b,c],policies,q)[0]
    assert set(scores)==set(m.NAMES)
    out = m.predict_one([b,c],policies,take(q,slice(0,1)))
    np.testing.assert_allclose(out['scores'],scores['wave'][0],atol=1e-8)
    assert np.max(abs(m.loc._gap(scores['wave'])-m.loc._gap(scores['wave_rank'])))<=.25+1e-10
    with pytest.raises(ValueError):
        m.predict_one([b,c],policies,q)


def test_published_matrix_includes_frozen_parent_rows():
    from pathlib import Path
    from experiments.pamf_phase2_practical.scalr_shared_run import arms
    configs = Path(__file__).resolve().parents[1]/'configs'
    def read(name):
        return json.loads((configs/f'pamf_phase2_scalr_{name}_20261226.json').read_text())
    parent = read('pressure')
    actual = read('wave')
    assert actual['previous_predictions']==parent['run_id']
    assert set(arms(actual))==set(arms(parent))|set(m.NAMES)
