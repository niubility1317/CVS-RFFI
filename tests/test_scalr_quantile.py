import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_shared_run as runner
from experiments.pamf_phase2_practical.milkr import scalr_quantile as q


def test_conflicting_retention_and_admission_constraints():
    # Two previous hits require b>=0.8, while a correctly identified arrival needs b<0.2.
    prev = np.zeros((3,6))
    now = np.zeros((3,7))
    now[:,6] = [.8,.1,.2]
    offsets,stats = q.thresholds(prev,now,np.array([0,0,6]),np.array([0,0,6]))
    np.testing.assert_allclose(stats[0],[2,1,1,.8,.2])
    assert offsets[3,0]==pytest.approx(.25)
    assert offsets[3,1]==0
    np.testing.assert_allclose(q.advance(prev,now,np.zeros(2)),q.prefix.advance(prev,now,1.,1.))


def test_only_observed_and_frozen_parent():
    configs = Path(__file__).resolve().parents[1]/'configs'
    def read(name):
        return json.loads((configs/f'pamf_phase2_scalr_{name}_20261226.json').read_text())
    cfg = read('quantile')
    runner.validate_observation(cfg)
    assert cfg['previous_predictions']==read('prefix')['run_id']
    assert set(runner.arms(cfg))==set(runner.arms(read('prefix')))|set(q.NAMES)
    with pytest.raises(ValueError):
        runner.validate_observation(dict(cfg,restoration=True))
