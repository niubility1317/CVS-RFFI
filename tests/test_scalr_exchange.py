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
        cfg=json.loads((root/f'pamf_phase2_scalr_{suffix}exchange_20261227.json').read_text())
        ref=load(suffix+'rephase')
        assert cfg['reference_run']==ref['run_id'] and cfg['units']==ref['units']
        c.check_plan(cfg)
        assert run.arms(cfg)==c.EXCHANGE_ARMS
        for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(shots=10),dict(seed=0),
                       dict(reference_run='other'),dict(committee_support='other'),dict(primary='periodic')]:
            with pytest.raises(ValueError):
                c.check_plan(dict(cfg,**change))


def test_geometry_matches_primal_solution_and_relabelling():
    rng=np.random.default_rng(72)
    y=np.repeat(np.arange(7),4)
    x=rng.normal(size=(28,12))
    q=rng.normal(size=(9,12))
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    q/=np.linalg.norm(q,axis=1,keepdims=True)
    G=c.exchange.Geometry.fit(x@x.T,y)
    d=G.distances(q@x.T)
    mu=x.reshape(7,4,-1).mean(1)
    diff=q[:,None]-mu
    scatter=(x-mu[y]).T@(x-mu[y])
    W=np.linalg.inv(np.eye(12)+scatter/(np.trace(scatter)/21))
    np.testing.assert_allclose(d[0],np.linalg.norm(diff,axis=-1),atol=1e-10)
    np.testing.assert_allclose(d[1]**2,((diff@W)*diff).sum(2),atol=1e-10)
    np.testing.assert_allclose(d[-1]**2,d[1]**2+d[2]**2,atol=1e-10)
    order=rng.permutation(7)
    other=c.exchange.Geometry.fit(x@x.T,order[y])
    np.testing.assert_allclose(other.distances(q@x.T)[:,:,order],d,atol=1e-10)
    np.testing.assert_allclose(other.separation[np.ix_(order,order)],G.separation,atol=1e-10)


def test_attribution_separates_group_and_rank():
    from experiments.pamf_phase2_practical.scalr_shared_score import transfer_rows
    y=np.arange(6)
    keys=('plain_old','plain_joint','kernel_old','kernel_joint','phase_old','rephase',
          'exchange_anchor','exchange','exchange_rank')
    pred={k:y.copy() for k in keys}
    rank={k:y.copy() for k in keys}
    pred['plain_old'][0]=rank['plain_old'][0]=1
    pred['plain_old'][2]=6
    r=next(transfer_rows({},pred,rank,y))
    np.testing.assert_allclose([r['rank'],r['gate'],r['net']],np.array([1.,1.,2.])*100/6)


def test_frozen_prefix_and_single_prediction(tmp_path):
    rng=np.random.default_rng(52)
    f=dict(example(451,130),observed_iq=rng.normal(size=(130,2,256)))
    classes=tuple(map(str,range(26)))
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'obs{i}' for i in range(130)])
    raw=dict(path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))))
    def start(key):
        return c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],readout=key,**raw)
    state,control=start('exchange'),start('rephase')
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
        state.frontiers[-1].save(tmp_path/f'exchange-{n}.npz')
        cut=end
        diag=[]
        batch=c.band_scores(state,query,diagnostics=diag)
        assert set(batch)==set(c.exchange.NAMES+c.exchange.DIAGNOSTICS)
        baseline=c.band_scores(control,query)
        if not n:
            np.testing.assert_allclose(batch['exchange'],baseline['rephase'])
            saved=batch['exchange'].copy()
        else:
            np.testing.assert_array_equal(batch['exchange_start'],batch['exchange'])
            np.testing.assert_array_equal(batch['exchange_off'][:,:6].argmax(1),saved.argmax(1))
    loaded=c.Registration.load(tmp_path,n=20,readout='exchange',policy_dir=tmp_path,
                               correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    row=take(query,slice(3,4))
    off=replace(loaded,correct_old=False)
    np.testing.assert_allclose(candidates(off,row)['scores'],batch['exchange_off'][3],atol=1e-8)
    values=candidates(loaded,row)
    np.testing.assert_allclose(values['scores'],batch['exchange'][3],atol=1e-8)
    assert values['rejection_enabled'] is False
    assert values['prototype_kind']=='whitened_kernel_plus_ridge_v1'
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
        c.periodic.Bank.load(tmp_path/'exchange-0.npz',state.methods[-1])
