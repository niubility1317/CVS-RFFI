import numpy as np
import pytest
from experiments.osr import revocation,handover as m


def test_nomination_requires_same_new_device():
    h = np.array([[1.,2.,5.,0.],[1.,2.,5.,0.],[1.,2.,5.,0.]])
    a = h.copy()
    a[1,3] = 6.
    a[2,0] = 7.
    col,lead,_ = m.nomination(a,h,2)
    assert col.tolist()==[2,2,2] and (lead>=0).tolist()==[True,False,False]
    cut,stats = m.transfer_limit(a,h,2,100.)
    assert np.isposinf(cut) and stats[-1]==0


def test_closed_claim_requires_replay_to_transfer():
    h = np.array([[4.,0.,5.,0.,7.,0.]])
    a = h.copy()
    a[0,2] = 1.
    cuts = np.zeros((3,3,11))
    cuts[:,2,1] = 100.
    limits = np.full((3,2),100.)
    bounds = np.zeros(3)
    first = m.replay(a,h,[2,4],cuts[:2],limits[:2],bounds[:2])
    assert (first<0).all()
    final = m.replay(a,h,[2,4,6],cuts,limits,bounds)
    assert (final[0]>=0).tolist()==[False,True]
    # Previous *base* rejected too. No new claim can pass from this handover alone.
    cuts[0,1,0]=10.
    assert (m.replay(a,h,[2,4,6],cuts,limits,bounds)<0).all()


def test_handover_nesting_and_single_record(tmp_path):
    rng = np.random.default_rng(41)
    x = rng.normal(size=(16,5,55,320)).astype('f')
    q = rng.normal(size=(39,55,320)).astype('f')
    a=b=None
    for lo,hi in [(0,6),(6,11),(11,16)]:
        init = dict(table=rng.normal(size=(4,139))*.001) if not lo else None
        args=list(map(str,range(lo,hi))),list(range(5*lo,5*hi)),x[lo:hi]
        a = m.Membership.register(*args,a,init,space=m.SPACE)
        b = revocation.Membership.register(*args,b,init,space=m.SPACE)
        s,h = a.scores(q,space=m.SPACE)
        t,_ = b.scores(q,space=m.SPACE)
        np.testing.assert_allclose(s[:,:6],t[:,:6])
        assert (s[:,5]<=s[:,6]).all() and (s[:,6]<=s[:,7]).all() and (s[:,7]<=s[:,4]).all()
    a.save(tmp_path/'state.npz')
    back = m.Membership.load(tmp_path/'state.npz')
    assert back.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(s[0,7])
    with pytest.raises(ValueError):
        revocation.Membership.load(tmp_path/'state.npz')
