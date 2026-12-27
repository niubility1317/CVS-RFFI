from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_confirm as c
from experiments.pamf_phase2_practical import scalr_shared_run as run
from experiments.pamf_phase2_practical.scalr_raw_handoff import candidates
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_matched_raw_only():
    root=Path(__file__).resolve().parents[1]/'configs'
    load=lambda key:json.loads((root/f'pamf_phase2_scalr_{key}_20261227.json').read_text())
    for suffix in ('','fresh_'):
        cfg=json.loads((root/f'pamf_phase2_scalr_{suffix}renew_20261227.json').read_text())
        ref=load(suffix+'concord')
        assert cfg['reference_run']==ref['run_id'] and cfg['units']==ref['units']
        c.check_plan(cfg)
        assert run.arms(cfg)==c.RENEW_ARMS and len(c.RENEW_ARMS)==39
        for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(shots=10),dict(seed=0),
                       dict(reference_run='other'),dict(committee_support='other'),dict(primary='periodic')]:
            with pytest.raises(ValueError):
                c.check_plan(dict(cfg,**change))


def test_conserved_transfer_and_unchanged_earlier_controls():
    from experiments.pamf_phase2_practical.scalr_shared_score import transfer_rows,cohort_rows
    y=np.tile(np.arange(26),2)
    for arms in (c.PRISM_ARMS,c.RENEW_ARMS):
        t={k:y.copy() for k in arms}
        s={k:y%6 for k in arms}
        key='renew' if arms==c.RENEW_ARMS else 'prism'
        t[key][0]=20
        t[key][1]=s[key][1]=2
        contrast='renewal' if key=='renew' else 'branches'
        a={r['contrast']:r for r in transfer_rows({},t,s,y)}
        assert a[contrast]['net']==pytest.approx(-100/6)
        assert a[contrast]['rank']==pytest.approx(-100/12)
        assert sum(r['to_arriving'] for r in cohort_rows(dict(n=20),t,y,16))==1


def test_disjoint_margin_and_winner_agreement():
    rng=np.random.default_rng(78)
    prev,base=rng.normal(size=(500,11)),rng.normal(size=(500,6))
    z,l,j,a,b=rng.normal(size=(5,500,16))
    teacher=rng.uniform(size=(500,6))
    ph=rng.normal(size=(2,500,16))
    d=rng.uniform(size=(4,500,16))
    pamf=rng.uniform(size=(500,16))
    args=(prev,base,base.argmax(1),z,l,ph,j,teacher,a,b,d,pamf)
    out=c.renew.advance(*args,'renew')
    rank=c.renew.advance(*args,'renew_rank')
    np.testing.assert_allclose(c.renew.loc.center(out[:,:6]),c.renew.loc.center(base+a[:,:6]+b[:,:6]))
    np.testing.assert_allclose(out[:,11:],rank[:,11:])
    diff=out[:,:11]-rank[:,:11]
    assert np.ptp(diff,axis=1).max()<1e-10 and np.max(abs(diff))<=1
    assert np.max(diff)>0 and np.min(diff)<0
    mismatch=(a+b).argmax(1)!=d[-1].argmin(1)
    np.testing.assert_allclose(diff[mismatch],0)
    for lo,hi in [(6,11),(11,16)]:
        sel=slice(lo,hi)
        plain=c.renew.advance(*args,'renew_old')
        disagree=pamf[:,sel].argmin(1)!=(a+b)[:,sel].argmax(1)
        np.testing.assert_allclose(c.renew.loc.center(out[disagree,sel]),c.renew.loc.center(plain[disagree,sel]))


def test_frozen_prefix_and_single_prediction(tmp_path):
    rng=np.random.default_rng(52)
    f=dict(example(451,130),observed_iq=rng.normal(size=(130,2,256)))
    classes=tuple(map(str,range(26)))
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'obs{i}' for i in range(130)])
    raw=dict(path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))))
    def start(key):
        return c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],readout=key,**raw)
    state,control=start('renew'),start('rephase')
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
        state.frontiers[-1].save(tmp_path/f'renew-{n}.npz')
        cut=end
        diag=[]
        batch=c.band_scores(state,query,diagnostics=diag)
        assert set(batch)==set(c.renew.NAMES+('renew_start',))
        baseline=c.band_scores(control,query)
        np.testing.assert_array_equal(batch['renew_gate'][:,:6].argmax(1),baseline['rephase'][:,:6].argmax(1))
        if not n:
            np.testing.assert_allclose(batch['renew'],baseline['rephase'])
            saved=batch['renew'].copy()
        else:
            np.testing.assert_array_equal(batch['renew_start'],batch['renew'])
            np.testing.assert_array_equal(batch['renew_off'][:,:6].argmax(1),saved.argmax(1))
    loaded=c.Registration.load(tmp_path,n=20,readout='renew',policy_dir=tmp_path,
                               correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    row=take(query,slice(3,4))
    off=replace(loaded,correct_old=False)
    np.testing.assert_allclose(candidates(off,row)['scores'],batch['renew_off'][3],atol=1e-8)
    values=candidates(loaded,row)
    np.testing.assert_allclose(values['scores'],batch['renew'][3],atol=1e-8)
    assert values['rejection_enabled'] is False
    assert values['prototype_kind']=='four_view_whitened_ridge_v1'
    np.testing.assert_allclose(values['prototype_distances'],diag[0][c.renew.DISTANCES.index('combined'),3],atol=1e-6)
    winner=values['candidate_order'][0]
    rival=classes.index(values['prototype_rival'])
    assert winner!=rival
    assert values['prototype_gap']==pytest.approx(values['prototype_distances'][rival]-values['prototype_distances'][winner])
    assert values['prototype_separation']>0
    assert len(loaded.frontiers[-1].spaces)==3
    assert len(diag[0])==len(c.renew.DISTANCES)
    assert not np.allclose(diag[0][-1],diag[0][-2])
    np.testing.assert_allclose(values['native_distances'],diag[0][-1,3],atol=1e-6)
    w=values['native_weights']
    assert len(w)==7 and np.isclose(np.sum(w),1) and np.min(w)>=.5/7
    direct=c.prism.pamf(state.methods[-1].features)
    assert direct.shape==(130,7,128)
    np.testing.assert_allclose(np.linalg.norm(direct,axis=2),1.,atol=1e-6)
    assert np.all(np.isfinite(values['local_distances']))
    order=np.array([8,3,0,4,3])
    for key,value in c.band_scores(loaded,take(query,order)).items():
        np.testing.assert_allclose(value,batch[key][order],atol=1e-8)
    with pytest.raises(ValueError):
        loaded.predict_one(query)
    with pytest.raises(ValueError):
        c.periodic.Bank.load(tmp_path/'renew-0.npz',state.methods[-1])
