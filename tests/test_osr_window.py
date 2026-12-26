import numpy as np
import pytest

from experiments.osr import window as m,admission


def iq(x):
    return np.stack((x.real,x.imag),axis=1)


def test_common_phase_amplitude_and_small_frequency_shift():
    rng = np.random.default_rng(26)
    x = rng.normal(size=(6,256))+1j*rng.normal(size=(6,256))
    # Periodic input keeps the wrapped phase estimate away from the discontinuity.
    x[:,:200] = np.tile(x[:,:20],10)+.03*x[:,:200]
    z = 3*x*np.exp(1j*(.003*np.arange(256)+1.))
    np.testing.assert_allclose(m.window(iq(x)),m.window(iq(z)),atol=1e-10)
    with pytest.raises(ValueError):
        m.window(np.zeros((1,2,256)))


def test_probe_windows_cannot_change_one_another_or_reference():
    rng = np.random.default_rng(59)
    packet = np.tile(rng.normal(size=(3,2,20)),13)[:,:,:256]
    w = m.window(packet)
    np.testing.assert_allclose(w,0.,atol=1e-10)
    for j,slot in enumerate(m.PROBES):
        new = packet.copy()
        new[:,:,20*slot:20*(slot+1)] *= .25
        difference = m.window(new)-w
        assert np.linalg.norm(difference[:,4*j:4*j+4])>1
        np.testing.assert_allclose(np.delete(difference,np.s_[4*j:4*j+4],axis=1),0.,atol=1e-12)


def test_quartet_reference_and_window_state(tmp_path):
    rng = np.random.default_rng(51)
    f = rng.normal(size=(11,5,m.DEPTH,320)).astype('f')
    q = rng.normal(size=(8,m.DEPTH,320)).astype('f')
    table = .001*rng.normal(size=(4,211))
    original = .001*rng.normal(size=(4,139))
    table[0] = 0.
    table[0,:138],table[0,-1] = original[3,:138],original[3,-1]
    a=b=None
    for start,end in [(0,6),(6,11)]:
        args=list(map(str,range(start,end))),list(range(start*5,end*5))
        a = m.Membership.register(*args,f[start:end],a,None if a else dict(table=table),space=m.SPACE)
        b = admission.Membership.register(*args,f[start:end,:,:55],b,None if b else dict(table=original),space=admission.SPACE)
        s,h = a.scores(q,space=m.SPACE)
        ref = b.scores(q[:,:55],space=admission.SPACE)[0]
        np.testing.assert_allclose(s[:,:2],ref[:,[2,5]],atol=1e-9)
        assert (s[:,1::2]<=s[:,::2]).all()
    a.save(tmp_path/'win.npz')
    back = m.Membership.load(tmp_path/'win.npz')
    assert back.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(s[0,-1])
    with pytest.raises(ValueError):
        back.verify_one(q[0],space=admission.SPACE)
