import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_shared_run as runner
from experiments.pamf_phase2_practical.milkr import scalr_modulate as m


def test_challenger_cannot_reverse_the_sign_of_protection():
    rng = np.random.default_rng(40)
    previous = rng.normal(size=(100,16))
    now = rng.normal(size=(100,26))
    low = m.advance(previous,now,1.,0.)
    high = m.advance(previous,now,1.,1.)
    for key in m.NAMES:
        actual = m.compare(previous,now,key)
        assert np.all(actual>=low-1e-10) and np.all(actual<=high+1e-10)
        np.testing.assert_allclose(m.loc.center(actual[:,:16]),m.loc.center(previous),atol=1e-10)
        np.testing.assert_array_equal(actual[:,16:],low[:,16:])


def test_matched_parent_and_raw_inputs():
    base = Path(__file__).resolve().parents[1]/'configs'
    def read(name):
        return json.loads((base/f'pamf_phase2_scalr_{name}_20261226.json').read_text())
    cfg=read('modulate')
    runner.validate_observation(cfg)
    assert cfg['previous_predictions']==read('relative')['run_id']
    assert set(runner.arms(cfg))==set(runner.arms(read('relative')))|set(m.NAMES)
    with pytest.raises(ValueError):
        runner.validate_observation(dict(cfg,restoration=True))
