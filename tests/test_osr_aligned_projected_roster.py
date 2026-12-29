import numpy as np
import pytest
from scipy.integrate import quad
from experiments.osr import aligned_projected_roster as runner,projected_roster_verifier as m


def test_affine_invariance_and_null_ties():
    r=np.random.default_rng(22)
    x=r.normal(size=(12,11))
    a,b=m.score(x,2.2)
    u,v=m.score(x*r.uniform(.05,5.,size=(12,1))+r.normal(size=(12,1)),2.2)
    np.testing.assert_allclose(u,a,atol=1.e-10)
    np.testing.assert_allclose(v,b,atol=1.e-10)
    c,d=m.score(np.ones_like(x),2.2)
    np.testing.assert_allclose(c,0.,atol=1.e-12)
    np.testing.assert_allclose(d,0.)


def test_directional_likelihood_integrates_to_one_and_matches_radius_integral():
    for dim in (5,10,15,25):
        def weight(x):
            return max(0.,1.-x*x)**((dim-3.)/2.)
        def tilted(x):
            return weight(x)*np.exp(m.evidence(np.array(x),dim,2.))
        mass=quad(tilted,-1.,1.)[0]/quad(weight,-1.,1.)[0]
        assert mass==pytest.approx(1.,abs=2.e-6)
        for c in (-.75,.215,.9):
            f=lambda r:r**(dim-1)*np.exp(-.5*r*r)
            ratio=quad(lambda r:f(r)*np.exp(2.*c*r-2.),0.,30.)[0]/quad(f,0.,30.)[0]
            assert m.evidence(np.array(c),dim,2.)==pytest.approx(np.log(ratio),abs=3.e-4)


def test_matched_shift_grows_with_genuine_separation():
    r=np.random.default_rng(9)
    x=r.normal(size=(200,11))
    y=np.arange(200)%11
    a=m.estimate(x,y)
    x[np.arange(200),y]+=1.5
    assert m.estimate(x,y)>a+.5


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_projectedset_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
