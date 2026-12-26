import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_confirm as c
from experiments.pamf_phase2_practical import scalr_shared_run as run
from experiments.pamf_phase2_practical.scalr_raw_handoff import candidates
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_plan_and_frozen_controls():
    root=Path(__file__).resolve().parents[1]/'configs'
    load=lambda key:json.loads((root/f'pamf_phase2_scalr_{key}_20261226.json').read_text())
    for method,ref in [('coherent','cycle'),('replay_coherent','confirm_cycle'),('confirm_coherent',None)]:
        cfg=load(method)
        if ref:
            assert cfg['reference_run']==load(ref)['run_id'] and cfg['units']==load(ref)['units']
        c.check_plan(cfg)
        assert run.arms(cfg)==c.COHERENT_ARMS
        for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(shots=20),dict(seed=0),
                       dict(reference_run='other'),dict(committee_support='other'),dict(units=cfg['units'][:-1])]:
            with pytest.raises(ValueError):
                c.check_plan(dict(cfg,**change))


def test_wrapping_and_common_offset():
    rng=np.random.default_rng(960)
    x=rng.normal(size=(17,256))+1j*rng.normal(size=(17,256))
    t=np.arange(256)
    for shift in [-.147,.04,.155]:
        ref=c.coherent.slope(x)
        np.testing.assert_allclose(c.coherent.slope(x*2j*np.exp(1j*shift*t)),
                                   ref*np.exp(80j*shift),atol=1e-9)
    gram=c.coherent.Bank.kernel(x,x)
    assert np.linalg.eigvalsh(gram).min()>-1e-9
    np.testing.assert_allclose(c.coherent.Bank.kernel(x[:1],x),gram[:,:1],atol=1e-9)
    assert np.isfinite(c.coherent.phase_gram(np.zeros_like(x),x)).all()


def test_memory_never_crosses_original_head_columns():
    previous=np.eye(11)[[0,1,7,8]]
    z=np.zeros((4,16))
    z[:,11]=1.
    phase=np.zeros((2,4,16))
    phase[:,2,7]=.6
    teacher=np.eye(6)[[0,0,0,0]]
    args=previous,z,z,phase,z,teacher
    diff=c.coherent.advance(*args,'coherent')-c.coherent.advance(*args,'co_product')
    np.testing.assert_allclose(diff[:,11:],0.)
    np.testing.assert_allclose(diff[[1,3]],0.)
    np.testing.assert_allclose(diff[[0,2],:11],1.5*np.tanh(1.))


def test_frozen_prefix_and_single_prediction(tmp_path):
    rng=np.random.default_rng(52)
    f=dict(example(451,130),observed_iq=rng.normal(size=(130,2,256)))
    classes=tuple(map(str,range(26)))
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'obs{i}' for i in range(130)])
    raw=dict(path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))))
    def start(key):
        return c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],readout=key,**raw)
    state,control=start('coherent'),start('cycle')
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
        state.frontiers[-1].save(tmp_path/f'coherent-{n}.npz')
        cut=end
        batch=c.band_scores(state,query,controls=True)
        assert set(batch)==set(c.COHERENT_ARMS)-{'R42'}
        baseline=c.band_scores(control,query,controls=True)
        for key in ('cycle','band_free','subband','parallel','spectral'):
            np.testing.assert_allclose(batch[key],baseline[key],atol=1e-8)
        if not n:
            np.testing.assert_allclose(batch['coherent'],baseline['band_free'])
    loaded=c.Registration.load(tmp_path,n=20,readout='coherent',policy_dir=tmp_path,
                               correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    row=take(query,slice(3,4))
    values=candidates(loaded,row)
    np.testing.assert_allclose(values['scores'],batch['coherent'][3],atol=1e-8)
    assert values['rejection_enabled'] is False
    order=np.array([8,3,0,4,3])
    for key,value in c.band_scores(loaded,take(query,order)).items():
        np.testing.assert_allclose(value,batch[key][order],atol=1e-8)
    with pytest.raises(ValueError):
        loaded.predict_one(query)
    with pytest.raises(ValueError):
        c.coherent.Bank.load(tmp_path/'coherent-0.npz',state.methods[-1])
