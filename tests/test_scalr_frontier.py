from pathlib import Path
import json

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_shared_run as runner
from experiments.pamf_phase2_practical.milkr import scalr_frontier as m
from experiments.pamf_phase2_practical.scalr_registration import Registration


def test_only_raw_and_full_paired_controls():
    configs = Path(__file__).resolve().parents[1]/'configs'
    cfg = json.loads((configs/'pamf_phase2_scalr_frontier_20261226.json').read_text())
    parent = json.loads((configs/'pamf_phase2_scalr_wave_20261226.json').read_text())
    runner.validate_observation(cfg)
    assert cfg['previous_predictions']==parent['run_id']
    assert set(runner.arms(cfg))==set(runner.arms(parent))|set(m.NAMES)
    for change in [dict(paths=['S1Q1']),dict(paths=['S0Q0','S1Q1']),dict(restoration=True)]:
        with pytest.raises(ValueError):
            runner.validate_observation(dict(cfg,**change))
    with pytest.raises(ValueError,match='raw'):
        Registration.start((),{},[],[],path='S1Q1',version='wrong',fixed={},readout='frontier')


def test_support_frontier_and_no_cross_record_dependence():
    y = np.repeat(np.arange(11),5)
    prior = np.eye(6)[y%6]
    now = np.eye(11)[y]
    now[0,7] = 1.2
    evidence = np.eye(11)[y]
    alpha,beta,deficit,counts,targets = m.choose(prior,now,prior,evidence,y,y)
    assert deficit==0 and np.all(counts>=targets) and counts[-1]==25
    assert 0<=alpha<=1 and 0<=beta<=1
    left = m.signals(prior,now,prior,evidence)
    right = m.signals(prior[:1],now[:1],prior[:1],evidence[:1])
    for a,b in zip(left,right):
        np.testing.assert_allclose(a[:1],b)
