import numpy as np
import pytest
from experiments.osr import aligned_protected_cohort as runner,protected_cohort_verifier as m
from experiments.osr import within_clock_verifier as previous


def test_registered_names_can_only_tighten_but_new_names_start_at_birth(monkeypatch):
    rng=np.random.default_rng(204)
    values=rng.normal(size=(4,13,5))
    states=[(n,t,0.,np.eye(5)) for n,t in zip(m.STAGES,values)]
    monkeypatch.setattr(m,"evaluate",lambda g,x,e:g)
    old=0
    locked=None
    for j,n in enumerate(m.STAGES):
        z=m.scores(states[:j+1],values[0],None)
        assert z.shape==(13,n,len(m.METHODS))
        for key in ("guarded","diagonal_guard","flat_guard","pa_guard","equal_guard","guarded_positive"):
            c=m.METHODS.index(key)
            if old:
                assert np.all(z[:,:old,c]<=locked[:,:,c])
        np.testing.assert_array_equal(z[:,old:,0],z[:,old:,1])
        assert np.all(z[:,:,0]<=z[:,:,1]) and np.all(z[:,:,0]<=z[:,:,3])
        old,locked=n,z


def test_correlated_view_shrinkage_stays_finite_and_does_not_tune_on_omitted_views():
    rng=np.random.default_rng(2)
    p,q=rng.normal(size=(2,60,9))
    p[:,0]=p[:,1]
    q[:,0]=q[:,1]
    (_,w),info=m.weights(p,q,6)
    assert np.isfinite(w).all() and info["condition"]<1.e4
    assert w[-1,0]==0. and w[0,0]==pytest.approx(w[1,0])


def test_reproduces_parent_views():
    rng=np.random.default_rng(202)
    v,e=m.measure(rng.normal(size=(33,*m.INPUT)))
    g=m.gallery(v[:30].reshape(6,5,-1),e[:30].reshape(6,5,-1))
    q=m.evaluate(g,v[30:],e[30:])
    z=previous.evaluate(g,v[30:],e[30:])
    np.testing.assert_allclose(q[:,[8,4,2]],z[:,[0,10,11]])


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_protect_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
    with pytest.raises(ValueError):
        previous.Bank.load(two,names,ids,space="s")
