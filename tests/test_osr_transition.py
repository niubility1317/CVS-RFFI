import numpy as np
import pytest

from experiments.osr.transition import Transition,replay,calibrate,event_cut
from experiments.osr.fusion import Fusion


def test_missing_identity_equals_physical_removal_from_every_snapshot():
    rng = np.random.default_rng(14)
    h = rng.normal(size=(40,16))
    cuts = rng.normal(size=(3,11))
    cuts[:,8:] = 0.
    y = np.arange(40)%16
    deleted = h.copy()
    deleted[np.arange(40),y] = -np.inf
    result = replay(deleted,[6,11,16],cuts)
    for i,c in enumerate(y):
        literal = np.delete(h[i:i+1],c,axis=1)
        counts = [n-int(c<n) for n in (6,11,16)]
        np.testing.assert_allclose(result[i],replay(literal,counts,cuts)[0],atol=1e-10)


def test_event_budget_and_tie_boundary():
    values = np.array([1.,1.,4.,4.,0.])
    mask = np.array([True,True,True,True,False])
    cut,skip = event_cut(values,mask,1)
    assert not skip and not (values[mask]>=cut).any()
    cut,skip = event_cut(values,mask,2)
    assert not skip and (values[mask]>=cut).sum()==2
    assert event_cut(values,mask,4)[1]
    rng = np.random.default_rng(4)
    counts,cuts = [],np.empty((0,11))
    for n in [6,11,16,26]:
        h = rng.normal(size=(n*5,n))
        row,audit = calibrate(h,counts,cuts)
        if counts:
            assert (audit[:,3]<=audit[:,2]).all() and (audit[:,2]==counts[-1]*5//50).all()
        counts.append(n)
        cuts=np.vstack((cuts,row))


def test_registration_continuity_and_replay(tmp_path):
    rng = np.random.default_rng(70)
    params = dict(table=rng.normal(size=(5,142))*.005)
    x = rng.normal(size=(11,5,43,320)).astype('f')
    q = rng.normal(size=(7,43,320)).astype('f')
    first = Transition.register(x[:6],params=params)
    state = Transition.register(x[6:],first)
    anchor = Fusion.register(x[6:],Fusion.register(x[:6],params=params))
    s,h = state.scores(q)
    np.testing.assert_allclose(s[:,:2],anchor.scores(q)[0][:,[3,6]],atol=1e-9)
    np.testing.assert_allclose(h[:,:6],first.scores(q)[1],atol=1e-9)
    assert np.all(s[:,1:]<=s[:,:1])
    state.save(tmp_path/'v.npz')
    copy = Transition.load(tmp_path/'v.npz')
    assert copy.verify_one(q[0],0)['margin']==pytest.approx(s[0,-1])
    with pytest.raises(ValueError):
        Transition.register(x[6:],first,params)
