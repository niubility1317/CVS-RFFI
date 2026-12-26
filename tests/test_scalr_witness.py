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
    pilot=load('witness')
    assert pilot['reference_run']==load('subband')['run_id'] and pilot['units']==load('subband')['units']
    confirm=load('confirm_witness')
    for cfg in (pilot,confirm):
        c.check_plan(cfg)
        assert run.arms(cfg)==c.WITNESS_ARMS
        for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(shots=10),
                       dict(reference_run='bad'),dict(units=cfg['units'][:-1])]:
            with pytest.raises(ValueError):
                c.check_plan(dict(cfg,**change))


def test_vote_does_not_reorder_and_old_confidence_limits_challenge():
    rng=np.random.default_rng(50)
    a=rng.normal(size=(40,11))
    b=rng.normal(size=(40,16))
    reference=c.subband.advance(a,b,b,'band_free')
    for choice in [a.argmax(1),11+b[:,11:].argmax(1)]:
        received=c.witness.advance(a,b,np.eye(16)[choice],'witness')
        np.testing.assert_allclose(np.ptp(received[:,:11]-a,axis=1),0,atol=1e-10)
        np.testing.assert_allclose(received[:,11:],reference[:,11:])
        change=received[:,0]-reference[:,0]
        if choice.max()<11:
            assert (change>=-1e-10).all() and (change>0).any()
            np.testing.assert_allclose(change[choice>=6],0.,atol=1e-10)
        else:
            assert (change<=1e-10).all() and (change<0).any()


def test_frozen_prefix_and_single_prediction(tmp_path):
    rng=np.random.default_rng(52)
    f=dict(example(451,130),observed_iq=rng.normal(size=(130,2,256)))
    classes=tuple(map(str,range(26)))
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'obs{i}' for i in range(130)])
    raw=dict(path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))))
    def start(key):
        return c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],readout=key,**raw)
    state,control=start('witness'),start('subband')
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
        state.frontiers[-1].save(tmp_path/f'witness-{n}.npz')
        cut=end
        batch=c.band_scores(state,query,controls=True)
        assert set(batch)==set(c.WITNESS_ARMS)-{'R42'}
        baseline=c.band_scores(control,query,controls=True)
        for key in ('band_free','subband','parallel','spectral'):
            np.testing.assert_allclose(batch[key],baseline[key],atol=1e-8)
        if not n:
            np.testing.assert_allclose(batch['witness'],baseline['band_free'])
    loaded=c.Registration.load(tmp_path,n=20,readout='witness',policy_dir=tmp_path,
                               correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    row=take(query,slice(3,4))
    values=candidates(loaded,row)
    np.testing.assert_allclose(values['scores'],batch['witness'][3],atol=1e-8)
    assert values['rejection_enabled'] is False
    order=np.array([8,3,0,4,3])
    for key,value in c.band_scores(loaded,take(query,order)).items():
        np.testing.assert_allclose(value,batch[key][order],atol=1e-8)
    with pytest.raises(ValueError):
        loaded.predict_one(query)
    with pytest.raises(ValueError):
        c.witness.Bank.load(tmp_path/'witness-0.npz',state.methods[-1])
