import json
from pathlib import Path
import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_pool_steer as p
from experiments.pamf_phase2_practical import scalr_steer_run as run
from experiments.pamf_phase2_practical.milkr.scalr_wave import project


def test_cross_identity_donors_and_individual_measurement():
    rng = np.random.default_rng(193)
    y = np.repeat(np.arange(11),5)
    x = project(rng.normal(size=(55,2,256)))
    held = y<3
    a = p.Angular.fit(x,y,~held)
    changed = x.copy()
    changed[held] = np.roll(x[held],2,axis=1)
    b = p.Angular.fit(changed,y,~held)
    for key in ('template','scatter','width','lags'):
        np.testing.assert_allclose(getattr(a,key),getattr(b,key),rtol=1e-10,atol=1e-12)
    other = project(rng.normal(size=(4,2,256)))
    scores = a.evidence(other)
    np.testing.assert_allclose(scores[:1],a.evidence(other[:1]),rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(scores[:,3:],b.evidence(other)[:,3:])
    assert not np.allclose(scores[:,:3],b.evidence(other)[:,:3])
    with pytest.raises(ValueError):
        p.Angular.fit(x,y,np.arange(len(y))>0)


def test_cached_matrix_and_steering_rotation():
    path = Path(__file__).parents[1]/'configs/pamf_phase2_scalr_steer_20261230.json'
    cfg = json.loads(path.read_text(encoding='utf8'))
    run.check(cfg)
    for bad in [dict(cached='wrong'),dict(gate='other'),dict(arms=['steer'])]:
        with pytest.raises(ValueError):
            run.check(dict(cfg,**bad))
    # A known phase tilt is removed by a negative rotation in the trial Fourier basis.
    xx = np.ones((1,256),complex)/16
    w = .02
    q = xx*np.exp(1j*np.arange(256)*w/80)
    prof = p.phase.parent.Profile.fit(xx)
    lag,t = p.phase.correlations(xx,prof)
    value = p.refine(q,prof,lag,t,xx.conj().T@xx)
    np.testing.assert_allclose(np.angle(value),w*prof.delays[0]/80,atol=1e-6)
