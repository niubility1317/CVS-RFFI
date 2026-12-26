import copy
from pathlib import Path
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_confirm as c
from experiments.pamf_phase2_practical.scalr_shared_run import arms
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


@pytest.mark.parametrize('suffix', ['', '_wave'])
def test_only_independent_approved_plan(suffix):
    path=Path(__file__).resolve().parents[1]/f'configs/pamf_phase2_scalr_confirm{suffix}_20261226.json'
    cfg=json.loads(path.read_text())
    c.check_plan(cfg)
    assert set(arms(cfg))==set(c.WAVE_ARMS if suffix else c.ARMS)
    for item in (dict(paths=['S0Q0']),dict(seed=2026092701),dict(previous_predictions='old'),
                 dict(anchor_support='P01'),dict(committee_support='old'),dict(units=cfg['units'][:1]*4)):
        with pytest.raises(ValueError):
            c.check_plan(dict(cfg,**item))
    bad=copy.deepcopy(cfg)
    bad['units'][0]['episode']='MIX03'
    with pytest.raises(ValueError):
        c.check_plan(bad)


@pytest.mark.parametrize('readout',['pressure','wave'])
def test_same_decision_and_heldout_controls_on_new_trajectory(readout):
    f = example(111,55)
    if readout=='wave':
        f['observed_iq'] = np.random.default_rng(63).normal(size=(55,2,256))
    names = tuple(map(str,range(11)))
    y = np.repeat(np.arange(11),5)
    ids = np.array([f'holdout{i}' for i in range(55)])
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    b = c.Registration.start(names[:6],take(f,slice(0,30)),y[:30],ids[:30],path='S1Q1',
                             version='new-B',fixed=rule,readout=readout)
    last = b.append(names[6:],take(f,slice(30,None)),y[30:],ids[30:],version='new-C')
    for state in (b,last):
        q = example(112,7)
        if readout=='wave':
            q['observed_iq'] = np.random.default_rng(71).normal(size=(7,2,256))
        values = c.evaluate(state,q)
        assert set(values)==set(c.WAVE_ARMS if readout=='wave' else c.ARMS)-{'R42'}
        direct = state.predict_one(take(q,slice(0,1)))
        np.testing.assert_allclose(direct['scores'],values[readout][0],atol=1e-8)
        if readout=='wave':
            combined = tuple(zip(state.waves,state.policies,state.corrections,strict=True))
            control = c.wave.infer(state.methods,combined,q)[0]
            for key in ('wave','wave_old',*c.wave.HELD):
                np.testing.assert_allclose(values[key],control[key],atol=1e-9)
            continue
        control = c.loc.infer(state.methods,q)[0]
        for name in c.loc.HELD:
            np.testing.assert_allclose(control[name],values[name],atol=1e-8)
    np.testing.assert_allclose(c.evaluate(b,q)['pressure'],c.evaluate(b,q)['parallel'])
