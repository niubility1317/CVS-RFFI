import numpy as np
import pytest
from scipy.special import logsumexp
from experiments.osr import revocation as m, admission


def test_competitive_pressure_uses_fixed_old_winner():
    x = np.array([[2.,1.,10.,0.],[-1.,2.,1.,3.]])
    z = m.renewal(x,2)
    for i,old in enumerate((0,1)):
        alt = logsumexp([0.,x[i,1-old]])
        new = np.logaddexp(alt,logsumexp(x[i,2:]))
        assert z[i,0]==pytest.approx(x[i,old]-new)
        assert z[i,1]==pytest.approx(alt-new)
    assert (z[:,1]<0).all()


def test_revocation_but_fresh_claim_can_reopen():
    h = np.array([[5.,0.,4.,0.,12.,0.]])
    cuts = np.zeros((3,3,11))
    cuts[:,1,0] = -5.
    limits = np.full((3,2),-np.inf)
    limits[1] = [2.,-1.]
    s = m.replay(h,h,[2,4],cuts[:2],limits[:2])
    assert (s<0).all()
    assert (m.replay(h,h,[2,4,6],cuts,limits)>=0).all()
    limits[1,0] = 0.
    s = m.replay(h,h,[2,4],cuts[:2],limits[:2])
    assert (s[0]>=0).tolist()==[True,False,True]


def test_controls_chain_and_snapshot(tmp_path):
    rng = np.random.default_rng(24)
    x = rng.normal(size=(16,5,55,320)).astype('f')
    q = rng.normal(size=(38,55,320)).astype('f')
    table = rng.normal(size=(4,139))*.002
    a=b=None
    for left,right in [(0,6),(6,11),(11,16)]:
        init = dict(table=table) if a is None else None
        args=list(map(str,range(left,right))),list(range(5*left,5*right)),x[left:right]
        prev=a
        a = m.Membership.register(*args,a,init,space=m.SPACE)
        b = admission.Membership.register(*args,b,init,space=m.SPACE)
        if prev:
            assert len(prev.gate.params['checks'])==len(prev.gate.counts)
        s,h = a.scores(q,space=m.SPACE)
        t,_ = b.scores(q,space=m.SPACE)
        np.testing.assert_allclose(s[:,:5],t[:,[0,1,2,3,5]])
        assert (s[:,5:]<=s[:,4:5]).all()
        assert (s[:,7]>=s[:,5:7].max(1)).all()
        counts=a.gate.params['checks']
        assert (counts[:,3:]<=counts[:,2:3]).all()
    a.save(tmp_path/'state.npz')
    loaded = m.Membership.load(tmp_path/'state.npz')
    assert loaded.verify_one(q[3],space=m.SPACE)['margin']==pytest.approx(s[3,-1])
    with pytest.raises(ValueError):
        admission.Membership.load(tmp_path/'state.npz')
