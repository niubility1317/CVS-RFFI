import numpy as np
import pytest

from experiments.osr import spectral as m
from experiments.osr import portable as ref


def test_phase_delay_and_amplitude_cancel_but_edge_rotation_is_visible():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(8,8,20))+1j*rng.normal(size=(8,8,20))
    expected = m.descriptors(x)
    k = np.fft.fftfreq(20)*20
    phase = .15*k[None,None,:]+rng.uniform(-3,3,(8,1,1))
    f = 2.6*np.fft.fft(x,axis=-1)*np.exp(1j*phase)
    observed = m.descriptors(np.fft.ifft(f,axis=-1))
    np.testing.assert_allclose(observed,expected,atol=1e-10)
    f[:,:,7] *= 1j
    moved = m.descriptors(np.fft.ifft(f,axis=-1))
    np.testing.assert_allclose(moved[:,:5],expected[:,:5],atol=1e-10)
    assert np.linalg.norm(moved[:,5]-expected[:,5])>1
    for a,b,c,g in m.PRODUCTS:
        assert len(g)==85 and np.all(a+b==g+c)


def test_no_edge_energy_is_finite_and_single_record_local():
    rng = np.random.default_rng(52)
    z = np.zeros((5,8,20),complex)
    z[:,:,m.ACTIVE] = rng.normal(size=(5,1,12))
    x = np.fft.ifft(z)
    h = m.descriptors(x)
    assert np.isfinite(h).all() and np.max(abs(h[:,4:]))<1e-9
    np.testing.assert_allclose(h[1:2],m.descriptors(x[1:2]),atol=1e-10)


def test_incremental_comparator_no_feature_space_mixing(tmp_path):
    rng = np.random.default_rng(67)
    x = rng.normal(size=(11,5,55,320)).astype('f')
    table = rng.normal(size=(4,139))*.0002
    q = rng.normal(size=(4,55,320)).astype('f')
    table[0,102:-1] = 0.
    frozen = np.zeros((5,142))
    frozen[3,:102],frozen[3,-1] = table[0,:102],table[0,-1]
    state = anchor = None
    for start,end in [(0,6),(6,11)]:
        ids = list(range(5*start,5*end))
        names = list(map(str,range(start,end)))
        state = m.Membership.register(names,ids,x[start:end],state,
            None if start else dict(table=table),space=m.SPACE)
        anchor = ref.Membership.register(names,ids,x[start:end,:,:43],anchor,
            None if start else dict(table=frozen),space=ref.SPACE)
        s,h = state.scores(q,space=m.SPACE)
        plain = anchor.scores(q[:,:43],space=ref.SPACE)[0]
        np.testing.assert_allclose(s[:,:2],plain[:,[0,7]],atol=1e-9)
        assert (s[:,1::2]<=s[:,::2]).all()
        for j,arm in enumerate(m.ARMS):
            v = state.verify_one(q[1],space=m.SPACE,arm=arm)
            assert v['margin']==pytest.approx(s[1,j])
            np.testing.assert_allclose(v['evidence'],h[1].reshape(4,-1)[j//2],atol=1e-8)
    state.save(tmp_path/'state.npz')
    loaded = m.Membership.load(tmp_path/'state.npz')
    np.testing.assert_array_equal(loaded.scores(q,space=m.SPACE)[0],s)
    with pytest.raises(ValueError):
        ref.Membership.load(tmp_path/'state.npz')
    with pytest.raises(ValueError):
        loaded.verify_one(q[1],space=ref.SPACE)
