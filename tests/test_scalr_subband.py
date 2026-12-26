import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_confirm as c
from experiments.pamf_phase2_practical import scalr_shared_run as run
from experiments.pamf_phase2_practical.scalr_raw_handoff import candidates
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_local_projector_invariance_and_query_isolation():
    rng=np.random.default_rng(48)
    x=rng.normal(size=(6,256))+1j*rng.normal(size=(6,256))
    ref=c.subband.gram(x,x)
    np.testing.assert_allclose(c.subband.gram(x*np.exp(.91j)*2.1,x),ref,atol=1e-9)
    assert np.linalg.eigvalsh(ref).min()>-1e-9
    np.testing.assert_allclose(c.subband.gram(x[:1],x),ref[:,:1],atol=1e-9)


def test_raw_scope_and_reference():
    base=Path(__file__).resolve().parents[1]/'configs'
    cfg=json.loads((base/'pamf_phase2_scalr_subband_20261226.json').read_text())
    ref=json.loads((base/'pamf_phase2_scalr_spectral_20261226.json').read_text())
    assert cfg['reference_run']==ref['run_id'] and cfg['units']==ref['units']
    assert set(run.arms(cfg))==set(c.SUBBAND_ARMS)
    c.check_plan(cfg)
    for change in (dict(paths=['S1Q1']),dict(restoration=True),dict(shots=20),
                   dict(reference_run='other'),dict(units=cfg['units'][:1]*2)):
        with pytest.raises(ValueError):
            c.check_plan(dict(cfg,**change))


def test_prefix_hold_preserves_within_group_differences():
    rng=np.random.default_rng(91)
    a,b,d=(rng.normal(size=(60,k)) for k in (16,26,26))
    result=c.subband.advance(a,b,d,'subband')
    np.testing.assert_allclose(np.ptp(result[:,:16]-a,axis=1),0.,atol=1e-10)
    hold=(a.argmax(1)<6)&(b.argmax(1)<16)
    assert hold.any()
    np.testing.assert_array_equal(result[hold].argmax(1),a[hold].argmax(1))


def test_registration_replay_and_per_record_decisions(tmp_path):
    rng=np.random.default_rng(59)
    f=dict(example(451,55),observed_iq=rng.normal(size=(55,2,256)))
    classes=tuple(map(str,range(11)))
    y=np.repeat(np.arange(11),5)
    ids=np.array([f'obs{i}' for i in range(55)])
    first=c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],path='S0Q0',
        version='first',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))),readout='subband')
    final=first.append(classes[6:],take(f,slice(30,None)),y[30:],ids[30:],version='second')
    query=dict(example(712,9),observed_iq=rng.normal(size=(9,2,256)))
    for state,n in [(first,0),(final,5)]:
        state.methods[-1].save(tmp_path/f'local-{n}.npz')
        state.waves[-1].save(tmp_path/f'wave-{n}.npz')
        state.frontiers[-1].save(tmp_path/f'subband-{n}.npz')
        if n:
            state.policies[-1].save(tmp_path/f'resample-{n}.npz')
            state.corrections[-1].save(tmp_path/f'pressure-{n}.npz')
        loaded=c.Registration.load(tmp_path,n=n,readout='subband',policy_dir=tmp_path,
                                   correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
        batch=c.band_scores(state,query,controls=True)
        assert set(batch)==set(c.SUBBAND_ARMS)-{'R42'}
        row=take(query,slice(3,4))
        signals=candidates(loaded,row)
        np.testing.assert_allclose(signals['scores'],batch['subband'][3],atol=1e-8)
        assert signals['rejection_enabled'] is False
        shuffled=take(query,np.array([8,3,0,4,3]))
        alt=c.band_scores(loaded,shuffled)
        for key in alt:
            np.testing.assert_allclose(alt[key],batch[key][[8,3,0,4,3]],atol=1e-8)
        base=replace(state,readout='spectral',frontiers=tuple(z.spectral for z in state.frontiers))
        np.testing.assert_allclose(base.predict_one(row)['scores'],batch['spectral'][3],atol=1e-8)
    with pytest.raises(ValueError):
        c.subband.Bank.load(tmp_path/'subband-5.npz',first.methods[0])
