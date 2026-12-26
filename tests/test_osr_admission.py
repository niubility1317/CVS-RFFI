import numpy as np
import pytest

from experiments.osr import spectral,admission as m


def test_winner_faces_all_competitors_in_both_views():
    h = np.array([[1.,0.,2.,3.,3.],[0.,0.,0.,0.,-2.]])
    plain = h[:,::-1]
    z,win,w = m.values(plain,h,3)
    assert w.tolist()==[3,3]
    for i,col in enumerate(w):
        def odds(a):
            return a[i,col]-np.log(1+np.exp(np.delete(a[i],col)).sum())
        assert z[i,1]==pytest.approx(odds(h))
        assert z[i,3]==pytest.approx(min(odds(h),odds(plain)))
    assert win.tolist()==[1.,0.]


def test_equality_protects_true_new_and_ties():
    v = np.array([-3.,1.,1.,5.])
    eligible = np.ones(len(v),bool)
    assert m.upper_cut(v,eligible,0)==-3.
    assert m.upper_cut(v,eligible,1)==1.
    assert m.upper_cut(v,eligible,2)==1.
    assert m.upper_cut(v,~eligible,0)==np.inf


def test_prefix_replay_and_new_class_budget(tmp_path):
    rng=np.random.default_rng(187)
    x = rng.normal(size=(16,5,55,320)).astype('f')
    table = rng.normal(size=(4,139))*.0003
    m1 = m2 = None
    q = rng.normal(size=(4,55,320)).astype('f')
    for a,b in [(0,6),(6,11),(11,16)]:
        args=list(map(str,range(a,b))),list(range(5*a,5*b)),x[a:b]
        first = dict(table=table) if not a else None
        m1 = spectral.Membership.register(*args,m1,first,space=m.SPACE)
        m2 = m.Membership.register(*args,m2,first,space=m.SPACE)
        s,h = m2.scores(q,space=m.SPACE)
        prior = m1.scores(q,space=m.SPACE)[0]
        np.testing.assert_allclose(s[:,:4],prior[:,[0,1,6,7]])
        np.testing.assert_array_equal(s,m2.gate.margins(h[:,:b],h[:,b:]))
        assert (s[:,3:]<=s[:,2:3]).all()
        assert np.all(m2.gate.audit[:,[0,2,3],7]<=m2.gate.audit[:,[0,2,3],6])
        assert np.all(m2.gate.audit[:,1,3]<=m2.gate.audit[:,1,2])
    m2.save(tmp_path/'state.npz')
    with pytest.raises(ValueError):
        spectral.Membership.load(tmp_path/'state.npz')
    back = m.Membership.load(tmp_path/'state.npz')
    for j,arm in enumerate(m.ARMS):
        v=back.verify_one(q[0],space=m.SPACE,arm=arm)
        assert v['margin']==pytest.approx(s[0,j])
        np.testing.assert_allclose(v['evidence'],h[0].reshape(2,-1)[int(j>=2)],atol=1e-8)
