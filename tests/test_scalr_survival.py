import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_shared_run as runner
from experiments.pamf_phase2_practical.milkr import scalr_survival as s


def test_cumulative_limits_and_error_budget():
    limits = [s.limits(k,n) for k,n in [(6,11),(11,16),(16,26)]]
    old = [a for a,b in limits]
    assert sum(old)==pytest.approx(.08)
    assert 1-np.prod(1-np.array(old))<=.08
    assert sum(b for a,b in limits[1:])==pytest.approx(.1)
    with pytest.raises(ValueError):
        s.limits(6,26)


def test_two_allowances_select_different_empirical_boundaries():
    previous = np.zeros((25,6))
    now = np.zeros((25,11))
    now[0,6] = .75
    now[1,6] = .25
    now[-1,6] = .50
    y = np.zeros(25,int)
    y[-1] = 6
    v,stats = s.Budget.select(previous,now,y,y)
    assert stats[0,3]==pytest.approx(.75)
    assert s.q.thresholds(previous,now,y,y)[1][0,3]==pytest.approx(.25)
    assert v[1,0]<v[-1,0]<v[0,0]


def test_only_raw_and_complete_parent():
    base = Path(__file__).resolve().parents[1]/'configs'
    def read(name):
        return json.loads((base/f'pamf_phase2_scalr_{name}_20261226.json').read_text())
    cfg=read('survival')
    runner.validate_observation(cfg)
    assert cfg['previous_predictions']==read('quantile')['run_id']
    assert set(runner.arms(cfg))==set(runner.arms(read('quantile')))|set(s.NAMES)
    with pytest.raises(ValueError):
        runner.validate_observation(dict(cfg,paths=['S1Q1']))
