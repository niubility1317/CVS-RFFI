import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_confirm as c
from experiments.pamf_phase2_practical import scalr_shared_run as run
from experiments.pamf_phase2_practical.scalr_raw_handoff import candidates
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_budget_and_raw_controls():
    root=Path(__file__).resolve().parents[1]/'configs'
    load=lambda key:json.loads((root/f'pamf_phase2_scalr_{key}_20261226.json').read_text())
    pilot=load('cycle')
    assert pilot['reference_run']==load('subband')['run_id'] and pilot['units']==load('subband')['units']
    confirm=load('confirm_cycle')
    for cfg in (pilot,confirm):
        c.check_plan(cfg)
        assert run.arms(cfg)==c.CYCLE_ARMS
        for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(shots=10),
                       dict(reference_run='bad'),dict(units=cfg['units'][:-1])]:
            with pytest.raises(ValueError):
                c.check_plan(dict(cfg,**change))


def test_phase_common_offset_and_boundaries():
    rng=np.random.default_rng(52)
    x=rng.normal(size=(15,256))+1j*rng.normal(size=(15,256))
    shift=np.exp(.013j*np.arange(256))
    ref=c.cycle.phase_gram(x,x)
    np.testing.assert_allclose(c.cycle.phase_gram(x*shift,x*shift),ref,atol=1e-9)
    np.testing.assert_allclose(c.cycle.phase_gram(x[:1]*2j,x),ref[:,:1],atol=1e-9)
    assert np.linalg.eigvalsh(ref).min()>-1e-9
    assert np.isfinite(c.cycle.phase_gram(np.zeros_like(x),x)).all()


def test_only_corroborated_old_get_extra_protection():
    prev=np.tile([1.,0.,0.,0.,0.,0.],(3,1))
    signal=np.zeros((3,11))
    signal[:,6]=1.
    delay=np.zeros((2,3,11))
    delay[:,0,0]=.5
    delay[:,1,6]=.5
    local=np.eye(11)[[0,0,6]]
    delta=c.cycle.advance(prev,signal,local,delay,'cycle')-c.cycle.advance(prev,signal,local,delay,'lag_free')
    np.testing.assert_allclose(delta[0,:6],np.tanh(1.))
    np.testing.assert_allclose(delta[1:],0.)
    np.testing.assert_allclose(delta[:,6:],0.)


def test_frozen_prefix_and_single_prediction(tmp_path):
    rng=np.random.default_rng(52)
    f=dict(example(451,130),observed_iq=rng.normal(size=(130,2,256)))
    classes=tuple(map(str,range(26)))
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'obs{i}' for i in range(130)])
    raw=dict(path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))))
    def start(key):
        return c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],readout=key,**raw)
    state,control=start('cycle'),start('subband')
    query=dict(example(712,9),observed_iq=rng.normal(size=(9,2,256)))
    cut=30
    for n in (0,5,10,20):
        end=(6+n)*5
        if n:
            def append(s):
                return s.append(classes[cut//5:end//5],take(f,slice(cut,end)),y[cut:end],ids[cut:end],version=str(n))
            state,control=append(state),append(control)
            state.policies[-1].save(tmp_path/f'resample-{n}.npz')
            state.corrections[-1].save(tmp_path/f'pressure-{n}.npz')
        state.methods[-1].save(tmp_path/f'local-{n}.npz')
        state.waves[-1].save(tmp_path/f'wave-{n}.npz')
        state.frontiers[-1].save(tmp_path/f'cycle-{n}.npz')
        cut=end
        batch=c.band_scores(state,query,controls=True)
        assert set(batch)==set(c.CYCLE_ARMS)-{'R42'}
        baseline=c.band_scores(control,query,controls=True)
        for key in ('band_free','subband','parallel','spectral'):
            np.testing.assert_allclose(batch[key],baseline[key],atol=1e-8)
        if not n:
            np.testing.assert_allclose(batch['cycle'],baseline['band_free'])
    loaded=c.Registration.load(tmp_path,n=20,readout='cycle',policy_dir=tmp_path,
                               correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    row=take(query,slice(3,4))
    values=candidates(loaded,row)
    np.testing.assert_allclose(values['scores'],batch['cycle'][3],atol=1e-8)
    assert values['rejection_enabled'] is False
    order=np.array([8,3,0,4,3])
    for key,value in c.band_scores(loaded,take(query,order)).items():
        np.testing.assert_allclose(value,batch[key][order],atol=1e-8)
    with pytest.raises(ValueError):
        loaded.predict_one(query)
    with pytest.raises(ValueError):
        c.cycle.Bank.load(tmp_path/'cycle-0.npz',state.methods[-1])
