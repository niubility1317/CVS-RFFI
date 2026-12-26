from dataclasses import replace
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_resample as m
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_weak_contrast_has_less_influence_than_consensus():
    unanimous = np.array([[[1.,0.]],[[1.,0.]],[[1.,0.]],[[1.,0.]],[[1.,0.]]])
    unstable = unanimous.copy()
    unstable[0,0,0] = -2.
    a = m.stability(unanimous,np.array([0]),np.array([1]))
    b = m.stability(unstable,np.array([0]),np.array([1]))
    assert 0 < b[0] < a[0] <= 1
    assert m.stability(unstable,np.array([1]),np.array([0]))[0]==pytest.approx(-b[0])


def test_committee_replay(tmp_path):
    f = example(831,55)
    names = tuple(map(str,range(11)))
    y = np.repeat(np.arange(11),5)
    ids = np.array([f'r{i}' for i in range(len(y))])
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    b = m.loc.Step.register(names[:6],take(f,slice(0,30)),y[:30],ids[:30],'S0Q0','b',rule,[])
    c = m.loc.Step.register(names,take(f,slice(30,None)),y[30:],ids[30:],'S0Q0','c',rule,[b])
    state = m.Committee.fit(c)
    assert len(state.models)==5 and all(len(a.y)==44 for a in state.models)
    path = tmp_path/'weights.npz'
    state.save(path)
    with pytest.raises(ValueError):
        m.Committee.load(path,replace(c,version='another-stage'))
    loads = [None,m.Committee.load(path,c)]
    query = example(829,9)
    full = m.infer([b,c],[None,state],query)[0]
    assert set(full)==set(m.NAMES)
    one = m.predict_one([b,c],loads,take(query,slice(0,1)))
    np.testing.assert_allclose(one['scores'],full['resample'][0],atol=1e-9)
    with pytest.raises(ValueError):
        m.predict_one([b,c],loads,query)
