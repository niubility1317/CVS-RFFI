import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_shared_run as runner
from experiments.pamf_phase2_practical.milkr import scalr_spectral as m



def test_shift_and_phase_symmetry():
    rng = np.random.default_rng(43)
    x = rng.normal(size=(16,256))+1j*rng.normal(size=(16,256))
    x = m.unit(x)
    k = m.gram(m.views(x),m.views(x))
    shifted = np.roll(x,11,axis=1)*np.exp(1.4j)
    np.testing.assert_allclose(m.gram(m.views(shifted),m.views(x)),k,atol=1e-10)
    assert np.linalg.eigvalsh(k).min()>-1e-10


def test_support_scope_and_query_independence():
    from types import SimpleNamespace
    rng = np.random.default_rng(43)
    y = np.repeat(np.arange(11),5)
    h = SimpleNamespace(version='id',path='S0Q0',names=range(11),y=y,ids=np.arange(55))
    bank = SimpleNamespace(stage='id',support=m.wave.project(rng.normal(size=(55,2,256))))
    q = rng.normal(size=(5,2,256))
    estimator = m.Spectral.fit(h,bank)
    value,held = estimator.evaluate(q)
    single,baseline = estimator.evaluate(q[:1])
    np.testing.assert_allclose(single,value[:,:1],atol=1e-9)
    for name in m.HELD:
        np.testing.assert_allclose(baseline[name],held[name][:1],atol=1e-9)
    h.path = 'S1Q1'
    with pytest.raises(ValueError):
        m.Spectral.fit(h,bank)


def test_protects_earlier_ranking():
    rng = np.random.default_rng(33)
    for k,n in [(6,11),(11,16),(16,26)]:
        previous = rng.normal(size=(19,k))
        current = rng.normal(size=(19,n))
        aux = rng.normal(size=(2,19,n))
        z = m.update(previous,current,aux,'spectral')
        np.testing.assert_allclose(m.loc.center(z[:,:k]),m.loc.center(previous),atol=1e-9)
        key = 'spec_always' if k==6 else 'spec_fixed'
        np.testing.assert_allclose(z,m.update(previous,current,aux,key),atol=1e-9)


def test_matched_parent_and_raw_inputs():
    base = Path(__file__).resolve().parents[1]/'configs'
    def read(name):
        return json.loads((base/f'pamf_phase2_scalr_{name}_20261226.json').read_text())
    cfg=read('spectral')
    runner.validate_observation(cfg)
    assert cfg['previous_predictions']==read('modulate')['run_id']
    assert set(runner.arms(cfg))==set(runner.arms(read('modulate')))|set(m.NAMES)
    with pytest.raises(ValueError):
        runner.validate_observation(dict(cfg,restoration=True))
