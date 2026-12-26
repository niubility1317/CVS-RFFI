import copy
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_confirm as c
from experiments.pamf_phase2_practical.scalr_shared_run import arms
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


@pytest.mark.parametrize('suffix', ['', '_r33'])
def test_independent_raw_only(suffix):
    cfg = json.loads((Path(__file__).resolve().parents[1]/f'configs/pamf_phase2_scalr_confirm_prefix_20261226{suffix}.json').read_text())
    c.check_plan(cfg)
    assert set(arms(cfg))==set(c.PREFIX_ARMS)
    for change in [dict(restoration=True),dict(paths=['S1Q1']),dict(pressure_support='earlier'),
                   dict(previous_predictions='old'),dict(seed=2026092701),dict(units=cfg['units'][:1]*2)]:
        with pytest.raises(ValueError):
            c.check_plan(dict(cfg,**change))
    bad = copy.deepcopy(cfg)
    bad['units'][0]['rx'] = '1-1'
    with pytest.raises(ValueError):
        c.check_plan(bad)


def test_fresh_receiver_matches_raw_single_readout():
    data = dict(example(411,55),observed_iq=np.random.default_rng(22).normal(size=(55,2,256)))
    names = tuple(map(str,range(11)))
    ids = np.array([f'r{i}' for i in range(55)])
    y = np.repeat(np.arange(11),5)
    cfg = json.loads(json.dumps(dict(fixed(),ridge=.01)))
    cfg['config'][1] = 'nearest'
    base = c.Registration.start(names[:6],take(data,slice(0,30)),y[:30],ids[:30],path='S0Q0',
                                version='raw-6',fixed=cfg,readout='prefix')
    last = base.append(names[6:],take(data,slice(30,None)),y[30:],ids[30:],version='raw-11')
    q = dict(example(522,6),observed_iq=np.random.default_rng(33).normal(size=(6,2,256)))
    for state in (base,last):
        out = c.evaluate(state,q)
        assert set(out)==set(c.PREFIX_ARMS)-{'R42'}
        single = state.predict_one(take(q,slice(0,1)))
        np.testing.assert_allclose(single['scores'],out['prefix'][0],atol=1e-8)
        controls = c.wave.infer(state.methods,tuple(zip(state.waves,state.policies,state.corrections)),q)[0]
        for key in ('wave','wave_old',*c.wave.HELD):
            np.testing.assert_allclose(controls[key],out[key],atol=1e-9)
    assert not np.allclose(c.evaluate(base,q)['parallel'],c.evaluate(base,q)['prefix'])


def test_inactive_bandwidth_keeps_multishot_predictions_and_single_shot_guard():
    from experiments.pamf_phase2_practical.milkr import scalr_incremental as inc
    for k in (1,4,5):
        cfg = json.loads(json.dumps(dict(fixed(),ridge=.01)))
        features = example(114,6*k)
        args = (features,np.repeat(np.arange(6),k),np.arange(6*k))
        before = inc.fit_B(*args,fixed=cfg)
        cfg['config'][1] = 'nearest'
        if k==1:
            with pytest.raises(ValueError):
                inc.fit_B(*args,fixed=cfg)
        else:
            after = inc.fit_B(*args,fixed=cfg)
            query = example(507,7)
            np.testing.assert_array_equal(before.evaluate(query)[0][0],after.evaluate(query)[0][0])
            assert cfg['config'][1]=='nearest'
        cfg['config'][1] = 'invalid'
        with pytest.raises(ValueError):
            inc.fit_B(*args,fixed=cfg)
