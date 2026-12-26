import copy
from pathlib import Path
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_confirm as c
from experiments.pamf_phase2_practical.scalr_shared_run import arms
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_only_independent_approved_plan():
    path=Path(__file__).resolve().parents[1]/'configs/pamf_phase2_scalr_confirm_20261226.json'
    cfg=json.loads(path.read_text())
    c.check_plan(cfg)
    assert set(arms(cfg))==set(c.ARMS)
    for item in (dict(paths=['S0Q0']),dict(seed=2026092701),dict(previous_predictions='old'),
                 dict(anchor_support='P01'),dict(units=cfg['units'][:1]*4)):
        with pytest.raises(ValueError):
            c.check_plan(dict(cfg,**item))
    bad=copy.deepcopy(cfg)
    bad['units'][0]['episode']='MIX03'
    with pytest.raises(ValueError):
        c.check_plan(bad)


def test_same_decision_and_heldout_controls_on_new_trajectory():
    f = example(111,55)
    names = tuple(map(str,range(11)))
    y = np.repeat(np.arange(11),5)
    ids = np.array([f'holdout{i}' for i in range(55)])
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    b = c.Registration.start(names[:6],take(f,slice(0,30)),y[:30],ids[:30],path='S1Q1',
                             version='new-B',fixed=rule,readout='pressure')
    last = b.append(names[6:],take(f,slice(30,None)),y[30:],ids[30:],version='new-C')
    for state in (b,last):
        q = example(112,7)
        values = c.evaluate(state,q)
        assert set(values)==set(c.ARMS)-{'R42'}
        direct = state.predict_one(take(q,slice(0,1)))
        np.testing.assert_allclose(direct['scores'],values['pressure'][0],atol=1e-8)
        control = c.loc.infer(state.methods,q)[0]
        for name in c.loc.HELD:
            np.testing.assert_allclose(control[name],values[name],atol=1e-8)
    np.testing.assert_allclose(c.evaluate(b,q)['pressure'],c.evaluate(b,q)['parallel'])
