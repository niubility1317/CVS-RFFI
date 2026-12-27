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
        cfg=json.loads((root/f'pamf_phase2_scalr_{suffix}concord_20261227.json').read_text())
        ref=load(suffix+'exchange')
        assert cfg['reference_run']==ref['run_id'] and cfg['units']==ref['units']
        c.check_plan(cfg)
        assert run.arms(cfg)==c.CONCORD_ARMS
        for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(shots=10),dict(seed=0),
                       dict(reference_run='other'),dict(committee_support='other'),dict(primary='periodic')]:
            with pytest.raises(ValueError):
                c.check_plan(dict(cfg,**change))


def test_preserved_initial_ranks_and_bounded_cohort_update():
    rng=np.random.default_rng(74)
    v,base=rng.normal(size=(112,11)),rng.normal(size=(112,6))
    z,local,joint,pooled,anchor=rng.normal(size=(5,112,16))
    teacher=rng.uniform(size=(112,6))
    phase=rng.normal(size=(2,112,16))
    d=rng.uniform(size=(4,112,16))
    common=v,base,base.argmax(1),z,local,phase,joint,teacher
    args=(*common,pooled,anchor,d)
    baseline=c.rephase.advance(*common,pooled,correct_old=True)
    out=c.concord.advance(*args,'concord')
    rank=c.concord.advance(*args,'concord_rank')
    np.testing.assert_allclose(c.concord.loc.center(out[:,:6]),c.concord.loc.center(baseline[:,:6]))
    np.testing.assert_allclose(out[:,11:],rank[:,11:])
    shift=out[:,:11]-rank[:,:11]
    assert np.max(abs(shift))<=1 and np.ptp(shift,axis=1).max()<1e-10
    ok=(d[1].argmin(1)==d[-1].argmin(1))&(d[1].argmin(1)!=(pooled+anchor).argmax(1))
    np.testing.assert_allclose(shift[~ok],0.)
    assert np.max(abs(shift[ok]))>0


def test_class_confusions_and_transfer_accounting():
    from experiments.pamf_phase2_practical.scalr_shared_score import transfer_rows,cohort_rows
    y=np.tile(np.arange(26),2)
    table={key:y.copy() for key in c.CONCORD_ARMS}
    limited={key:pred%6 for key,pred in table.items()}
    table['concord'][13]=18
    table['concord'][21]=0
    table['concord'][1]=11
    table['concord'][2]=limited['concord'][2]=4
    flows=list(cohort_rows(dict(n=20),table,y,16))
    for r in flows:
        assert r['correct']+r['to_original']+r['to_previous']+r['to_arriving']==r['count']
    assert sum(r['to_previous'] for r in flows)==1
    gain={r['contrast']:r for r in transfer_rows({},table,limited,y)}
    assert gain['main']['net']==pytest.approx(-100/6)
    assert gain['main']['rank']==pytest.approx(-100/12)
    assert gain['main']['gate']==pytest.approx(-100/12)


def test_frozen_prefix_and_single_prediction(tmp_path):
    rng=np.random.default_rng(52)
    f=dict(example(451,130),observed_iq=rng.normal(size=(130,2,256)))
    classes=tuple(map(str,range(26)))
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'obs{i}' for i in range(130)])
    raw=dict(path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))))
    def start(key):
        return c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],readout=key,**raw)
    state,control=start('concord'),start('rephase')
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
        state.frontiers[-1].save(tmp_path/f'concord-{n}.npz')
        cut=end
        diag=[]
        batch=c.band_scores(state,query,diagnostics=diag)
        assert set(batch)==set(c.concord.NAMES+('concord_start',))
        baseline=c.band_scores(control,query)
        np.testing.assert_array_equal(batch['concord'][:,:6].argmax(1),baseline['rephase'][:,:6].argmax(1))
        if not n:
            np.testing.assert_allclose(batch['concord'],baseline['rephase'])
            saved=batch['concord'].copy()
        else:
            np.testing.assert_array_equal(batch['concord_start'],batch['concord'])
            np.testing.assert_array_equal(batch['concord_off'][:,:6].argmax(1),saved.argmax(1))
    loaded=c.Registration.load(tmp_path,n=20,readout='concord',policy_dir=tmp_path,
                               correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    row=take(query,slice(3,4))
    off=replace(loaded,correct_old=False)
    np.testing.assert_allclose(candidates(off,row)['scores'],batch['concord_off'][3],atol=1e-8)
    values=candidates(loaded,row)
    np.testing.assert_allclose(values['scores'],batch['concord'][3],atol=1e-8)
    assert values['rejection_enabled'] is False
    assert values['prototype_kind']=='four_view_whitened_ridge_v1'
    np.testing.assert_allclose(values['prototype_distances'],diag[0][-1,3],atol=1e-6)
    winner=values['candidate_order'][0]
    rival=classes.index(values['prototype_rival'])
    assert winner!=rival
    assert values['prototype_gap']==pytest.approx(values['prototype_distances'][rival]-values['prototype_distances'][winner])
    assert values['prototype_separation']>0
    assert np.all(np.isfinite(values['local_distances']))
    order=np.array([8,3,0,4,3])
    for key,value in c.band_scores(loaded,take(query,order)).items():
        np.testing.assert_allclose(value,batch[key][order],atol=1e-8)
    with pytest.raises(ValueError):
        loaded.predict_one(query)
    with pytest.raises(ValueError):
        c.periodic.Bank.load(tmp_path/'concord-0.npz',state.methods[-1])
