import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_confirm as c
from experiments.pamf_phase2_practical.scalr_shared_run import arms
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_exact_unrestored_schedule():
    path=Path(__file__).resolve().parents[1]/'configs/pamf_phase2_scalr_confirm_survival_20261226.json'
    cfg=json.loads(path.read_text())
    c.check_plan(cfg)
    assert set(arms(cfg))==set(c.SURVIVAL_ARMS)
    for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(previous_predictions='old'),
                   dict(primary='prefix'),dict(seed=2026092701),dict(units=cfg['units'][:1]*4)]:
        with pytest.raises(ValueError):
            c.check_plan(dict(cfg,**change))


def test_shared_evidence_matches_each_deployed_state():
    rng = np.random.default_rng(37)
    f = dict(example(352,55),observed_iq=rng.normal(size=(55,2,256)))
    names = tuple(map(str,range(11)))
    y = np.repeat(np.arange(11),5)
    ids = np.array([f'k{i}' for i in range(len(y))])
    first = c.Registration.start(names[:6],take(f,slice(0,30)),y[:30],ids[:30],path='S0Q0',
                version='first',fixed=json.loads(json.dumps(dict(fixed(),ridge=.01))),readout='survival')
    last = first.append(names[6:],take(f,slice(30,None)),y[30:],ids[30:],version='second')
    rival = c.budget.Budget.fit(last.methods,last.waves[-1])
    query = dict(example(322,7),observed_iq=rng.normal(size=(7,2,256)))
    for state in (first,last):
        reference = (None,rival)[:len(state.methods)]
        answers = c.survival_scores(state,reference,query)
        assert set(answers)==set(c.SURVIVAL_ARMS)-{'R42'}
        for key in ('wave','prefix','quantile','survival'):
            compared = replace(state,readout=key,frontiers=reference if key=='quantile' else state.frontiers)
            one = compared.predict_one(take(query,slice(0,1)))
            np.testing.assert_allclose(one['scores'],answers[key][0],atol=1e-8)
    with pytest.raises(ValueError):
        c.survival_scores(last,(None,replace(rival,stage='wrong')),query)
