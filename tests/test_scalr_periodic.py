import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_confirm as c
from experiments.pamf_phase2_practical import scalr_shared_run as run
from experiments.pamf_phase2_practical.scalr_raw_handoff import candidates
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_raw_conditions_and_fixed_panels():
    root=Path(__file__).resolve().parents[1]/'configs'
    load=lambda key:json.loads((root/f'pamf_phase2_scalr_{key}_20261226.json').read_text())
    for suffix in ('','replay_','confirm_','fresh_'):
        cfg=load(suffix+'periodic')
        if suffix!='fresh_':
            ref=load(suffix+'endorse')
            assert cfg['reference_run']==ref['run_id'] and cfg['units']==ref['units']
        c.check_plan(cfg)
        assert run.arms(cfg)==c.PERIODIC_ARMS
        for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(shots=10),dict(seed=0),
                       dict(reference_run='other'),dict(committee_support='other'),dict(primary='endorse')]:
            with pytest.raises(ValueError):
                c.check_plan(dict(cfg,**change))


@pytest.mark.parametrize('width,length',[(21,252),(47,470)])
def test_profile_is_label_blind_and_batch_independent(width,length):
    rng=np.random.default_rng(60)
    v=rng.normal(size=width)+1j*rng.normal(size=width)
    x=np.tile(v,(24,length//width))*np.exp(1j*rng.normal(0,.002,(24,1))*np.arange(length))
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    a=c.periodic.Profile.fit(x)
    assert a.delays[1]-a.delays[0]==width
    assert a.window.shape[1]==length
    y=x[:5]*np.exp(1j*.28)
    np.testing.assert_allclose(a.transform(y[[1,0,1]]),a.transform(y)[[1,0,1]],atol=1e-10)
    np.testing.assert_allclose(c.periodic.Profile.fit(x[::-1]).transform(y),a.transform(y),atol=1e-10)
    with pytest.raises(ValueError):
        a.transform(y[:,:-1])


@pytest.mark.parametrize('initial',[6,9])
def test_shared_policy_relabels_every_cohort(initial):
    rng=np.random.default_rng(70+initial)
    v=rng.normal(size=(30,initial))
    teacher=rng.normal(size=v.shape)
    order=rng.permutation(initial)
    other=v[:,order]
    for count in (4,7,5):
        k=v.shape[1]
        order=np.r_[order,k+rng.permutation(count)]
        z,local,joint=rng.normal(size=(3,len(v),k+count))
        phase=rng.normal(size=(2,len(v),k+count))
        v=c.periodic.advance(v,z,local,phase,joint,teacher,'periodic')
        other=c.periodic.advance(other,z[:,order],local[:,order],phase[:,:,order],joint[:,order],
                                 teacher[:,order[:initial]],'periodic')
        np.testing.assert_allclose(other,v[:,order],atol=1e-10)


def test_held_identity_not_used_for_domain_profile():
    rng=np.random.default_rng(62)
    x=rng.normal(size=(40,256))+1j*rng.normal(size=(40,256))
    y=np.arange(40)//5
    use=~((y<6)&(y%2==0))
    def estimate(z):
        return c.periodic.Mapping.fit(z,c.subband.gram(z,z)[0],y,use).profile
    profile=estimate(x)
    x[~use]=x[~use,::-1]
    other=estimate(x)
    np.testing.assert_array_equal(profile.delays,other.delays)
    np.testing.assert_allclose(profile.window,other.window,atol=1e-10)


def test_omission_identifies_single_winner():
    from experiments.pamf_phase2_practical.scalr_shared_score import omit_each_tx
    rows=[dict(path='S0Q0',pool='P',rx='X',arm=a,n=n,tx=str(i),
               recall=60.+(10 if a=='periodic' and i==0 and n else 0))
          for a in ['periodic','endorse'] for n in [0,20] for i in range(6+n)]
    diffs=omit_each_tx(rows,'S0Q0')
    assert len(diffs)==26 and diffs['0']==0 and min(v for k,v in diffs.items() if k!='0')>0


def test_frozen_prefix_and_single_prediction(tmp_path):
    rng=np.random.default_rng(52)
    f=dict(example(451,130),observed_iq=rng.normal(size=(130,2,256)))
    classes=tuple(map(str,range(26)))
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'obs{i}' for i in range(130)])
    raw=dict(path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))))
    def start(key):
        return c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],readout=key,**raw)
    state,control=start('periodic'),start('endorse')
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
        state.frontiers[-1].save(tmp_path/f'periodic-{n}.npz')
        cut=end
        batch=c.band_scores(state,query)
        assert set(batch)==set((*c.periodic.NAMES,*c.periodic.HELD))
        baseline=c.band_scores(control,query)
        if not n:
            np.testing.assert_allclose(batch['period_late'],baseline['endorse'])
    loaded=c.Registration.load(tmp_path,n=20,readout='periodic',policy_dir=tmp_path,
                               correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    row=take(query,slice(3,4))
    values=candidates(loaded,row)
    np.testing.assert_allclose(values['scores'],batch['periodic'][3],atol=1e-8)
    assert values['rejection_enabled'] is False
    order=np.array([8,3,0,4,3])
    for key,value in c.band_scores(loaded,take(query,order)).items():
        np.testing.assert_allclose(value,batch[key][order],atol=1e-8)
    with pytest.raises(ValueError):
        loaded.predict_one(query)
    with pytest.raises(ValueError):
        c.periodic.Bank.load(tmp_path/'periodic-0.npz',state.methods[-1])
