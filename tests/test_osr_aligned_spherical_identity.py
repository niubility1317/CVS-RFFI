import numpy as np
import pytest
from scipy.integrate import quad
from experiments.osr import aligned_spherical_identity as runner,spherical_identity_verifier as m


def test_sphere_normalization_matches_direct_integration_and_moment():
    for d in (2,3,11,105):
        for k in (0.,.1,1.,16.,130.):
            def integral(t):
                return quad(lambda theta: np.exp(t*np.cos(theta))*np.sin(theta)**(d-2),0.,np.pi,epsabs=1.e-13)[0]
            assert m.partition(d,k)==pytest.approx(np.log(integral(k)/integral(0.)),abs=1.e-8)
        for r in (.12,.8,.995):
            k=m.concentration(d,r)
            a=.00001*max(k,1.)
            assert (m.partition(d,k+a)-m.partition(d,k-a))/(2.*a)==pytest.approx(r,abs=1.e-7)


def test_orthogonal_changes_do_not_change_directional_odds():
    g=np.random.default_rng(18)
    v=g.normal(size=(7,1,12))+g.normal(size=(7,5,12))
    q=g.normal(size=(15,12))
    p=np.linalg.qr(g.normal(size=(12,12)))[0]
    a=m.likelihood(m.parameters(v),q)
    assert np.std(a[:,:,0])>.01
    np.testing.assert_allclose(a,m.likelihood(m.parameters(v@p),q@p),atol=1.e-9)


def test_no_between_identity_signal_is_neutral():
    v=np.ones((6,5,4))
    a=m.likelihood(m.parameters(v),np.eye(4))
    np.testing.assert_allclose(a[:,:,[0,1,3]],0.,atol=1.e-7)


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(186)
    iq=rng.normal(size=(57,*m.INPUT))
    ids=tuple(range(55))
    names=tuple("abcdefghijk")
    b=m.Bank()
    b.register(iq[:30],names[:6],ids[:30],space="s")
    first=tmp_path/"six.npz"
    b.save(first)
    with pytest.raises(ValueError):
        b.register(iq[30:55],names[6:],ids[:25],space="s")
    assert len(b.names)==6
    b.register(iq[30:55],names[6:],ids[30:],space="s")
    two=tmp_path/"eleven.npz"
    b.save(two)
    with pytest.raises(ValueError):
        m.Bank.load(first,names,ids,space="s")
    with pytest.raises(ValueError):
        m.Bank.load(two,names,ids,space="q")
    with pytest.raises(ValueError):
        m.Bank.load(two,names[::-1],ids,space="s")
    loaded=m.Bank.load(two,names,ids,space="s")
    raw=m.scores(b.model,*m.measure(iq[-2:]))
    np.testing.assert_allclose(raw,m.scores(loaded.model,*m.measure(iq[-2:])),atol=1.e-10)
    base=rng.normal(size=(2,11,len(runner.CONTROL)))
    matrix=runner.fuse(base,raw)
    for j in (0,10):
        for k in m.METHODS:
            u=loaded.verify(iq[-1],names[j],base[-1,j,runner.CONTROL.index("locked_clipped")],space="s",method=k)
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_sphere_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
