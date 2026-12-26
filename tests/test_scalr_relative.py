import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_shared_run as runner
from experiments.pamf_phase2_practical.milkr import scalr_relative as m


def test_bounded_shift_preserves_order_and_rewards_more_certain_group():
    previous = np.array([[3.,1.,0.],[3.,1.,0.],[3.,1.,0.]])
    now = np.array([[1.,0.,0.,2.,1.],[1.,0.,0.,2.,0.],[1.,0.,0.,2.,-1.]])
    base = m.prefix.advance(previous,now,1.,1.)
    score = m.compare(previous,now,'relative')
    np.testing.assert_allclose(m.loc.center(score[:,:3]),m.loc.center(previous))
    np.testing.assert_allclose(base[:,3:],score[:,3:])
    delta = score[:,0]-base[:,0]
    assert .5>delta[0]>delta[1]==0>delta[2]>-.5


def test_single_route_and_parent():
    base = Path(__file__).resolve().parents[1]/'configs'
    def read(name):
        return json.loads((base/f'pamf_phase2_scalr_{name}_20261226.json').read_text())
    cfg = read('relative')
    runner.validate_observation(cfg)
    assert cfg['previous_predictions']==read('survival')['run_id']
    assert set(runner.arms(cfg))==set(runner.arms(read('survival')))|set(m.NAMES)
    with pytest.raises(ValueError):
        runner.validate_observation(dict(cfg,paths=['S1Q1']))
