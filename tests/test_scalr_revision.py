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
    for suffix in ('','replay_','confirm_','fresh_'):
        cfg=load(suffix+'revision')
        ref=load(suffix+'periodic')
        assert cfg['reference_run']==ref['run_id'] and cfg['units']==ref['units']
        c.check_plan(cfg)
        assert run.arms(cfg)==c.REVISION_ARMS
        for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(shots=10),dict(seed=0),
                       dict(reference_run='other'),dict(committee_support='other'),dict(primary='periodic')]:
            with pytest.raises(ValueError):
                c.check_plan(dict(cfg,**change))


def test_require_changed_initial_decision_and_check_challenger():
    v=np.eye(11)[[0,1,2,7]]
    orig=np.array([1,1,0,0])
    z=np.zeros((4,16))
    z[:,13]=1.
    local=z.copy()
    phase=np.zeros((2,4,16))
    joint=z.copy()
    joint[0,0]=1.5
    teacher=np.eye(6)[[1,0,0,0]]
    args=v,z,local,phase,joint,teacher
    base=c.periodic.advance(*args,'periodic')
    diff=c.revision.advance(*args,orig,'revision')-base
    np.testing.assert_allclose(diff[0,:11],2.*np.tanh(1.))
    np.testing.assert_allclose(diff[1:],0.)
    np.testing.assert_allclose(diff[:,11:],0.)


def test_original_and_arriving_label_renaming():
    rng=np.random.default_rng(64)
    for k in (5,10):
        raw=rng.normal(size=(61,k))
        teacher=rng.normal(size=raw.shape)
        v=rng.normal(size=raw.shape)
        order=rng.permutation(k)
        initial=raw[:,order].argmax(1)
        alt=v[:,order]
        for count in (6,7):
            sz=v.shape[1]
            order=np.r_[order,sz+rng.permutation(count)]
            x,l,j=rng.normal(size=(3,61,sz+count))
            ph=rng.normal(size=(2,61,sz+count))
            v=c.revision.advance(v,x,l,ph,j,teacher,raw.argmax(1),'revision')
            alt=c.revision.advance(alt,x[:,order],l[:,order],ph[:,:,order],j[:,order],
                                   teacher[:,order[:k]],initial,'revision')
            np.testing.assert_allclose(v[:,order],alt,atol=1e-10)


def test_frozen_prefix_and_single_prediction(tmp_path):
    rng=np.random.default_rng(52)
    f=dict(example(451,130),observed_iq=rng.normal(size=(130,2,256)))
    classes=tuple(map(str,range(26)))
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'obs{i}' for i in range(130)])
    raw=dict(path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))))
    def start(key):
        return c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],readout=key,**raw)
    state,control=start('revision'),start('periodic')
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
        state.frontiers[-1].save(tmp_path/f'revision-{n}.npz')
        cut=end
        batch=c.band_scores(state,query)
        assert set(batch)==set(c.revision.NAMES)
        baseline=c.band_scores(control,query)
        if not n:
            np.testing.assert_allclose(batch['revision'],baseline['periodic'])
    loaded=c.Registration.load(tmp_path,n=20,readout='revision',policy_dir=tmp_path,
                               correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    row=take(query,slice(3,4))
    values=candidates(loaded,row)
    np.testing.assert_allclose(values['scores'],batch['revision'][3],atol=1e-8)
    assert values['rejection_enabled'] is False
    order=np.array([8,3,0,4,3])
    for key,value in c.band_scores(loaded,take(query,order)).items():
        np.testing.assert_allclose(value,batch[key][order],atol=1e-8)
    with pytest.raises(ValueError):
        loaded.predict_one(query)
    with pytest.raises(ValueError):
        c.periodic.Bank.load(tmp_path/'revision-0.npz',state.methods[-1])
