import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_shared_run as run
from experiments.pamf_phase2_practical.milkr import scalr_guard as guard


def test_unchanged_for_unanimous_new_and_historical_new():
    past = np.array([[2.,0.,0.,0.,0.,0.,0.,0.],[0.,0.,0.,0.,0.,0.,2.,0.]])
    now = np.column_stack((past,np.array([[4.,0.],[1.,0.]])))
    extra = np.stack((now,now))
    plain = guard.prior.update(past,now,extra,'spectral')
    np.testing.assert_allclose(plain,guard.update(past,now,extra,'guard'))


def test_credibility_counts_and_nonnegative_shift():
    rng = np.random.default_rng(28)
    prev = rng.normal(size=(201,6))
    now = rng.normal(size=(201,11))
    aux = rng.normal(size=(2,201,11))
    base = guard.prior.update(prev,now,aux,'spectral')
    a = guard.update(prev,now,aux,'guard')
    b = guard.update(prev,now,aux,'guard_vote')
    c = guard.update(prev,now,aux,'guard_margin')
    assert (base<=a+1e-9).all() and (a<=b+1e-9).all() and (b<=c+1e-9).all()
    assert (a>base+1e-9).any()
    np.testing.assert_allclose(np.ptp(a[:,:6]-prev,axis=1),0.,atol=1e-10)
    np.testing.assert_array_equal(a[:,6:],base[:,6:])


def test_only_raw_matched_parent():
    def read(key):
        path = Path(__file__).resolve().parents[1]/'configs'/f'pamf_phase2_scalr_{key}_20261226.json'
        return json.loads(path.read_text())
    cfg,base = read('guard'),read('spectral')
    assert cfg['previous_predictions']==base['run_id'] and cfg['units']==base['units']
    assert set(run.arms(cfg))==set(run.arms(base))|set(guard.NAMES)
    run.validate_observation(cfg)
    for bad in (dict(paths=['S1Q1']),dict(restoration=True)):
        with pytest.raises(ValueError):
            run.validate_observation(dict(cfg,**bad))
