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
        cfg=json.loads((root/f'pamf_phase2_scalr_{suffix}quorum_20261227.json').read_text())
        ref=load(suffix+'revision')
        assert cfg['reference_run']==ref['run_id'] and cfg['units']==ref['units']
        c.check_plan(cfg)
        assert run.arms(cfg)==c.QUORUM_ARMS
        for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(shots=10),dict(seed=0),
                       dict(reference_run='other'),dict(committee_support='other'),dict(primary='periodic')]:
            with pytest.raises(ValueError):
                c.check_plan(dict(cfg,**change))


def test_nearest_uses_support_only_and_is_permutation_equivariant():
    rng=np.random.default_rng(68)
    y=np.repeat(np.arange(7),4)
    basis=np.exp(1j*rng.normal(size=len(y)))
    x=np.exp(1j*rng.normal(size=21))
    g=rng.uniform(size=(len(x),len(y)))
    score=c.quorum.nearest(basis,y,x,g)
    cols=rng.permutation(7)
    idx=rng.permutation(len(y))
    alt=c.quorum.nearest(basis[idx],cols[y[idx]],x,g[:,idx])
    np.testing.assert_allclose(score,alt[:,cols])
    np.testing.assert_allclose(score[[2]],c.quorum.nearest(basis,y,x[[2]],g[[2]]))
    with pytest.raises(ValueError):
        c.quorum.nearest(basis[:7],np.arange(7),x,g[:,:7])


def test_rank_preserves_group_max_and_quorum_only_protects_stable():
    v=np.eye(8)[[1,1,1,6]]
    prior=np.array([1,1,0,2])
    z=np.zeros((4,11))
    z[:,9]=1.
    teacher=np.eye(5)[[1,1,1,2]]
    phase=np.zeros((2,4,11))
    joint=np.zeros_like(z)
    local=np.zeros_like(z)
    local[1,10]=2.
    peak=np.zeros_like(z)
    peak[:,10]=3.
    args=v,z,local,phase,joint,teacher,prior
    parent=c.revision.advance(*args,'revision')
    rank=c.quorum.advance(*args,peak,'nearest_rank')
    out=c.quorum.advance(*args,peak,'quorum')
    np.testing.assert_allclose(rank[:,8:].max(1),parent[:,8:].max(1))
    assert np.all(rank[:,8:].argmax(1)==2)
    np.testing.assert_allclose(rank[0,8:]-out[0,8:],.5*np.tanh(1.))
    np.testing.assert_allclose(rank[1:],out[1:])
    np.testing.assert_allclose(out[:,:8],parent[:,:8])


def test_frozen_prefix_and_single_prediction(tmp_path):
    rng=np.random.default_rng(52)
    f=dict(example(451,130),observed_iq=rng.normal(size=(130,2,256)))
    classes=tuple(map(str,range(26)))
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'obs{i}' for i in range(130)])
    raw=dict(path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))))
    def start(key):
        return c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],readout=key,**raw)
    state,control=start('quorum'),start('revision')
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
        state.frontiers[-1].save(tmp_path/f'quorum-{n}.npz')
        cut=end
        batch=c.band_scores(state,query)
        assert set(batch)==set(c.quorum.NAMES)
        baseline=c.band_scores(control,query)
        if not n:
            np.testing.assert_allclose(batch['quorum'],baseline['revision'])
    loaded=c.Registration.load(tmp_path,n=20,readout='quorum',policy_dir=tmp_path,
                               correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    row=take(query,slice(3,4))
    values=candidates(loaded,row)
    np.testing.assert_allclose(values['scores'],batch['quorum'][3],atol=1e-8)
    assert values['rejection_enabled'] is False
    order=np.array([8,3,0,4,3])
    for key,value in c.band_scores(loaded,take(query,order)).items():
        np.testing.assert_allclose(value,batch[key][order],atol=1e-8)
    with pytest.raises(ValueError):
        loaded.predict_one(query)
    with pytest.raises(ValueError):
        c.periodic.Bank.load(tmp_path/'quorum-0.npz',state.methods[-1])
