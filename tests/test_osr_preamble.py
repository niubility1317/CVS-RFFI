import numpy as np
import pytest
from experiments.osr.preamble import align, error, Preamble, source_fit, logistic, measurements


def test_signed_offset_and_held_window():
    rng = np.random.default_rng(10)
    x = rng.normal(size=256)+1j*rng.normal(size=256)
    x[20:180] = np.tile(x[20:40],8)
    rx = x*np.exp(1j*(.78-.15*np.arange(256)/20))
    raw = np.stack([rx.real,rx.imag])[None]
    fixed,omega = align(raw)
    assert float(omega[0])==pytest.approx(-.15)
    raw[:,:,204:252] = 0.
    another,same = align(raw)
    np.testing.assert_array_equal(omega,same)
    np.testing.assert_array_equal(fixed[:,:204],another[:,:204])
    assert error(fixed,another,5)[0,0]>error(fixed,fixed,5)[0,0]


def test_relative_channel_predicts_disjoint_segment():
    rng = np.random.default_rng(99)
    x = rng.normal(size=(4,256))+1j*rng.normal(size=(4,256))
    q = x+.45j*np.roll(x,2,axis=1)
    a = error(x,q,5)
    b = error(x,q,1)
    assert a.diagonal().max()<.01
    assert b.diagonal().min()>.06
    assert np.array_equal(np.argmin(a,axis=1),np.arange(4))


def test_source_and_single_packet_replay(tmp_path):
    with pytest.raises(ValueError):
        source_fit(None,np.array([1,3,4,6,8]),None,None,None)
    rng = np.random.default_rng(105)
    params = dict(mu=np.zeros(105),sd=np.ones(105))
    for key in ['exposed_','control_']:
        for i,m,n in [(0,105,10),(2,10,6),(4,6,1)]:
            params[f'{key}w{i}'] = .1*rng.normal(size=(n,m))
            params[f'{key}b{i}'] = np.zeros(n)
    x = rng.normal(size=(7,5,23,320))
    q = rng.normal(size=(9,23,320))
    z = measurements(q,x[:3],params)
    params['coeff'] = logistic(z,np.arange(9)%3)
    initial = Preamble.register(x[:3],params=params)
    with pytest.raises(ValueError):
        Preamble.register(x[3:],initial,params)
    model = Preamble.register(x[3:],initial)
    model.save(tmp_path/'state.npz')
    state = Preamble.load(tmp_path/'state.npz')
    s,_ = model.scores(q)
    assert state.verify_one(q[1],4)['margin']==pytest.approx(s[1,7])
    assert np.all(s[:,7]<=s[:,5])
    assert np.all(s[:,6]<=s[:,4])
    assert np.allclose(model.x,x)
