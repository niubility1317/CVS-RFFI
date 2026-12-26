import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_confirm as c
from experiments.pamf_phase2_practical.scalr_shared_run import arms
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_independent_quantile_contract():
    cfg = json.loads((Path(__file__).resolve().parents[1]/'configs/pamf_phase2_scalr_confirm_quantile_20261226.json').read_text())
    c.check_plan(cfg)
    assert set(arms(cfg))==set(c.QUANTILE_ARMS)
    for change in [dict(paths=['S1Q1']),dict(previous_predictions='earlier'),dict(seed=2026092701),
                   dict(primary='prefix'),dict(units=cfg['units'][:2]*2)]:
        with pytest.raises(ValueError):
            c.check_plan(dict(cfg,**change))
    bad = copy.deepcopy(cfg)
    bad['units'][1]['episode'] = 'MIX03'
    with pytest.raises(ValueError):
        c.check_plan(bad)


def test_matched_raw_confirmation():
    data = dict(example(522,55),observed_iq=np.random.default_rng(98).normal(size=(55,2,256)))
    names = tuple(map(str,range(11)))
    y = np.repeat(np.arange(11),5)
    ids = np.asarray([f'row{i}' for i in range(len(y))])
    first = c.Registration.start(names[:6],take(data,slice(0,30)),y[:30],ids[:30],
              path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))),readout='quantile')
    current = first.append(names[6:],take(data,slice(30,None)),y[30:],ids[30:],version='c')
    q = dict(example(633,4),observed_iq=np.random.default_rng(100).normal(size=(4,2,256)))
    for state in (first,current):
        outputs = c.evaluate(state,q)
        assert set(outputs)==set(c.QUANTILE_ARMS)-{'R42'}
        for name in ['quantile','prefix']:
            other = c.Registration(state.methods,state.policies,name,state.corrections,state.waves,state.frontiers)
            np.testing.assert_allclose(outputs[name][0],other.predict_one(take(q,[0]))['scores'],atol=1e-9)
        if state is first:
            np.testing.assert_allclose(outputs['prefix'],outputs['quantile'])
