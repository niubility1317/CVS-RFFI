import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_pressure as m
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_only_recoverable_group_errors_count():
    scores = np.array([[2.,1,3,0],[4.,1,2,3],[1.,4,3,2],[2.,1,3,0]])
    past,batch,_ = m.opportunities(scores,np.array([0,3,0,2]),2)
    assert past.tolist()==[True,False,False,False]
    assert batch.tolist()==[False,True,False,False]
    assert m.shrink(0,0,5)==0
    assert 0<m.shrink(4,1,5)==-m.shrink(1,4,5)


def test_physical_trajectory_and_bound_state(tmp_path):
    f = example(282,55)
    names = tuple(map(str,range(11)))
    y = np.repeat(np.arange(11),5)
    ids = np.array([f'r{i}' for i in range(len(y))])
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    b = m.loc.Step.register(names[:6],take(f,slice(0,30)),y[:30],ids[:30],'S0Q0','b',rule,[])
    c = m.loc.Step.register(names,take(f,slice(30,None)),y[30:],ids[30:],'S0Q0','c',rule,[b])
    rule = m.Pressure.fit([b,c])
    assert 0<=rule.old_missed+rule.new_missed<=rule.valid<=55
    rule.save(tmp_path/'policy.npz')
    with pytest.raises(ValueError):
        m.Pressure.load(tmp_path/'policy.npz','d')
    loaded = m.Pressure.load(tmp_path/'policy.npz','c')
    committee = [None,m.votes.Committee.fit(c)]
    q = example(553,7)
    values = m.infer([b,c],committee,[None,rule],q)[0]
    result = m.predict_one([b,c],committee,[None,loaded],take(q,slice(0,1)))
    assert set(values)==set(m.NAMES)
    np.testing.assert_allclose(result['scores'],values['pressure'][0],atol=1e-8)


def test_published_matrix_includes_frozen_parent_rows():
    from pathlib import Path
    from experiments.pamf_phase2_practical.scalr_shared_run import arms
    configs = Path(__file__).resolve().parents[1]/'configs'
    def read(name):
        return json.loads((configs/f'pamf_phase2_scalr_{name}_20261226.json').read_text())
    parent = read('resample')
    actual = read('pressure')
    assert actual['previous_predictions']==parent['run_id']
    assert set(arms(actual))==set(arms(parent))|set(m.NAMES)
