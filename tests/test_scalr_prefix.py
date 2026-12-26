import json
from pathlib import Path

import numpy as np
import pytest
from experiments.pamf_phase2_practical import scalr_shared_run as runner
from experiments.pamf_phase2_practical.milkr import scalr_prefix as m


def test_all_old_pairwise_margins_preserved_and_new_classes_can_win():
    rng = np.random.default_rng(103)
    prev = rng.normal(size=(128,11))
    now = rng.normal(size=(128,16))
    z = m.advance(prev,now,1.,1.)
    np.testing.assert_allclose(m.loc.center(z[:,:11]),m.loc.center(prev),atol=1e-12)
    np.testing.assert_allclose(m.loc.center(z[:,11:]),m.loc.center(now[:,11:]),atol=1e-12)
    winner = z.argmax(1)
    assert np.all((winner==prev.argmax(1))|(winner>=11))
    assert (winner>=11).any() and (winner<11).any()


def test_only_observed_and_matched_parent():
    configs = Path(__file__).resolve().parents[1]/'configs'
    def config(solver):
        return json.loads((configs/f'pamf_phase2_scalr_{solver}_20261226.json').read_text())
    cfg = config('prefix')
    runner.validate_observation(cfg)
    assert set(runner.arms(cfg))==set(runner.arms(config('frontier')))|set(m.NAMES)
    assert cfg['previous_predictions']==config('frontier')['run_id']
    assert cfg['wave_support']==config('wave')['run_id']
    with pytest.raises(ValueError):
        runner.validate_observation(dict(cfg,paths=['S1Q1']))
