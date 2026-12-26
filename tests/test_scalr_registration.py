"""Fresh receiver activation and append/reload on the public registration API."""
import json
import numpy as np
import pytest
from experiments.pamf_phase2_practical.scalr_registration import Registration
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


@pytest.mark.parametrize('readout',['pressure','quality','wave','frontier','prefix','quantile','survival','relative','modulate','spectral'])
def test_registration_round_trip_with_physical_support(tmp_path,readout):
    f = example(431,55)
    if readout in ('wave','frontier','prefix','quantile','survival','relative','modulate','spectral'):
        f['observed_iq'] = np.random.default_rng(41).normal(size=(55,2,256))
    names = tuple(map(str,range(11)))
    y = np.repeat(np.arange(11),5)
    ids = np.array([f'r{i}' for i in range(len(y))])
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    b = Registration.start(names[:6],take(f,slice(0,30)),y[:30],ids[:30],path='S0Q0',
                           version='example-b',fixed=rule,readout=readout)
    c = b.append(names[6:],take(f,slice(30,None)),y[30:],ids[30:],version='example-c')
    b.methods[0].save(tmp_path/'local-0.npz')
    c.methods[-1].save(tmp_path/'local-5.npz')
    filename = 'quality-5.npz' if readout=='quality' else 'resample-5.npz'
    c.policies[-1].save(tmp_path/filename)
    c.corrections[-1].save(tmp_path/'pressure-5.npz')
    if readout in ('wave','frontier','prefix','quantile','survival','relative','modulate','spectral'):
        c.waves[0].save(tmp_path/'wave-0.npz')
        c.waves[1].save(tmp_path/'wave-5.npz')
    if readout in ('frontier','quantile','survival','spectral'):
        c.frontiers[-1].save(tmp_path/f'{readout}-5.npz')
    stored = Registration.load(tmp_path,readout=readout,n=5,policy_dir=tmp_path,correction_dir=tmp_path,wave_dir=tmp_path,frontier_dir=tmp_path,budget_dir=tmp_path)
    one = example(722,1)
    if readout in ('wave','frontier','prefix','quantile','survival','relative','modulate','spectral'):
        one['observed_iq'] = f['observed_iq'][:1]
    actual = stored.predict_one(one)
    assert not actual['rejection_enabled'] and actual['winner']==actual['classes'][actual['candidate_order'][0]]
    np.testing.assert_allclose(actual['scores'],c.predict_one(one)['scores'],atol=1e-8)
    assert b.predict_one(one)['group_gap'] is None
    with pytest.raises(ValueError):
        stored.predict_received(np.zeros((2,256),np.float32),reader=None,bridge=None,engine=object(),
                                source_classes=names[:6])
