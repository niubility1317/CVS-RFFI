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
    load=lambda key:json.loads((root/f'pamf_phase2_scalr_{key}_20261226.json').read_text())
    for suffix in ('','fresh_'):
        cfg=json.loads((root/f'pamf_phase2_scalr_{suffix}rephase_20261227.json').read_text())
        ref=load(suffix+'revision')
        assert cfg['reference_run']==ref['run_id'] and cfg['units']==ref['units']
        c.check_plan(cfg)
        assert run.arms(cfg)==c.REPHASE_ARMS
        for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(shots=10),dict(seed=0),
                       dict(reference_run='other'),dict(committee_support='other'),dict(primary='periodic')]:
            with pytest.raises(ValueError):
                c.check_plan(dict(cfg,**change))


def test_transfer_map_excludes_held_identities_and_ignores_class_names():
    rng=np.random.default_rng(70)
    y=np.repeat(np.arange(11),5)
    x=c.rephase.wave.project(rng.normal(size=(len(y),2,256)))
    xx=x.copy()
    mask=~((y<6)&(y%2==0))
    xx[~mask]=np.roll(xx[~mask],11,axis=1)
    def fit(z,labels):
        return c.rephase.Adaptation.fit(z,labels,c.subband.gram(z,z)[0],mask,None)
    a,b=fit(x,y),fit(xx,y)
    for field in ('delays','window','template','width','lags'):
        np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
    assert not np.array_equal(a.coef,b.coef)  # fixed classifier still sees all support
    perm=rng.permutation(11)
    h=fit(x,perm[y])
    g=c.subband.gram(x[:4],x)[0]
    np.testing.assert_allclose(a.scores(x[:4],g),h.scores(x[:4],g)[:,perm],atol=1e-9)
    with pytest.raises(ValueError):
        c.rephase.Adaptation.fit(x,y,c.subband.gram(x,x)[0],np.arange(len(y))%5==0,None)


def test_group_max_preserved_and_no_cumulative_overcounting():
    rng=np.random.default_rng(70)
    previous,base,teacher=[rng.normal(size=(32,n)) for n in (11,6,6)]
    z,local,joint,aux=rng.normal(size=(4,32,16))
    phase=rng.normal(size=(2,32,16))
    args=previous,base,base.argmax(1),z,local,phase,joint,teacher,aux
    on=c.rephase.advance(*args,correct_old=True)
    off=c.rephase.advance(*args,correct_old=False)
    ref=c.revision.advance(previous,z,local,phase,joint,teacher,args[2],'revision')
    for sl in (slice(0,6),slice(6,11),slice(11,None)):
        np.testing.assert_allclose(on[:,sl].max(1),ref[:,sl].max(1))
    np.testing.assert_allclose(off[:,:11],ref[:,:11])
    np.testing.assert_allclose(on[:,6:],off[:,6:])
    np.testing.assert_allclose(c.rephase.loc.center(on[:,:6]),c.rephase.loc.center(base+aux[:,:6]))


def test_frozen_prefix_and_single_prediction(tmp_path):
    rng=np.random.default_rng(52)
    f=dict(example(451,130),observed_iq=rng.normal(size=(130,2,256)))
    classes=tuple(map(str,range(26)))
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'obs{i}' for i in range(130)])
    raw=dict(path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))))
    def start(key):
        return c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],readout=key,**raw)
    state,control=start('rephase'),start('revision')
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
        state.frontiers[-1].save(tmp_path/f'rephase-{n}.npz')
        cut=end
        batch=c.band_scores(state,query)
        assert set(batch)==set(c.rephase.NAMES+c.rephase.HELD)
        baseline=c.band_scores(control,query)
        if not n:
            np.testing.assert_allclose(batch['rephase'],baseline['revision'])
            saved=batch['rephase'].copy()
        else:
            np.testing.assert_array_equal(batch['phase_start'],batch['rephase'])
            np.testing.assert_array_equal(batch['phase_off'][:,:6].argmax(1),saved.argmax(1))
    loaded=c.Registration.load(tmp_path,n=20,readout='rephase',policy_dir=tmp_path,
                               correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    row=take(query,slice(3,4))
    off=replace(loaded,correct_old=False)
    np.testing.assert_allclose(candidates(off,row)['scores'],batch['phase_off'][3],atol=1e-8)
    values=candidates(loaded,row)
    np.testing.assert_allclose(values['scores'],batch['rephase'][3],atol=1e-8)
    assert values['rejection_enabled'] is False
    order=np.array([8,3,0,4,3])
    for key,value in c.band_scores(loaded,take(query,order)).items():
        np.testing.assert_allclose(value,batch[key][order],atol=1e-8)
    with pytest.raises(ValueError):
        loaded.predict_one(query)
    with pytest.raises(ValueError):
        c.periodic.Bank.load(tmp_path/'rephase-0.npz',state.methods[-1])
