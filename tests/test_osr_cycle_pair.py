import numpy as np
import pytest

from experiments.osr import cycle_pair as m
from experiments.osr import mirror


def test_periodic_signal_matches_both_delay_conventions():
    rng = np.random.default_rng(46)
    omega = np.array([-1.1, .4])
    base = rng.normal(size=(2,20))+1j*rng.normal(size=(2,20))
    wave = np.tile(base,(1,7))*np.exp(1j*omega[:,None]*np.arange(140)/20)
    def packet(start):
        x = np.zeros((2,256),complex)
        x[:,start:start+140] = wave
        return np.stack((x.real,x.imag),axis=1)
    a = m.block(packet(64),64)
    np.testing.assert_allclose(a,m.block(packet(40),40))
    np.testing.assert_allclose(a[:,0]+1j*a[:,1],np.exp(1j*omega),atol=1e-12)
    with pytest.raises(ValueError):
        m.block(np.zeros((1,2,256)),64)


def test_phase_difference_is_the_only_new_term():
    rng = np.random.default_rng(46)
    a,b = rng.normal(size=(2,31,57,320))
    q,bank = a[:1],b[1:].reshape(6,5,57,320)
    out = m.evidence(q,bank)[0]
    np.testing.assert_array_equal(out[..., :8],out[..., 12:20])
    qa = q[0,-2:,0]+1j*q[0,-2:,1]
    ra = bank[:,:,-2:,0]+1j*bank[:,:,-2:,1]
    mag = (abs(qa)-abs(ra))**2
    add = 2*abs(qa)*abs(ra)*(1-np.cos(np.angle(qa)-np.angle(ra)))
    np.testing.assert_allclose(out[0,:,20:22],(mag+add).mean(1))
    np.testing.assert_allclose(out[0,:,22:],np.median(mag+add,axis=1))


def test_frozen_prefix_discards_mirror_and_rejects_wrong_ids(tmp_path):
    rng=np.random.default_rng(46)
    x=rng.normal(size=(2,57,320)).astype('f')
    z=rng.normal(size=(2,2,256))
    np.savez(tmp_path/'fit.npz',x=x,ids=[0,1],role='fit',space=mirror.SPACE)
    a=m.cached(tmp_path,'fit',[0,1],z,z)
    np.testing.assert_array_equal(a,m.extend(x[:,:55],z,z))
    with pytest.raises(ValueError):
        m.cached(tmp_path,'fit',[1,0],z,z)
    np.savez(tmp_path/'fit.npz',x=x,ids=[0,1],role='query',space=mirror.SPACE)
    with pytest.raises(ValueError):
        m.cached(tmp_path,'fit',[0,1],z,z)
