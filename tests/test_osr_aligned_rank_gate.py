import numpy as np
import pytest
from experiments.osr import aligned_rank_gate as runner,rank_gate_verifier as m


def test_rank_resolution_and_conservative_ties(monkeypatch):
    monkeypatch.setattr(m,"evaluate",lambda state,x,e:x)
    q=np.array([[-1.]*3,[0.]*3,[4.]*3,[40.]*3])
    for n in m.STAGES:
        f=[(None,np.tile(np.arange(n)[:,None],(1,3)))]*5
        a,b=m.rank(f,q,None)
        np.testing.assert_allclose(a[:,0],np.array([1,6,26,5*n+1])/(5*n+1))
        assert np.all(b>=.02)
        assert (a[0,0]<.02)==(n>6)


def test_outer_reference_not_used_for_estimation(monkeypatch):
    def fit(a,b):
        return a.flatten()
    def evaluate(state,x,e):
        assert not set(x.ravel()).intersection(state)
        return np.zeros((len(x),3))
    monkeypatch.setattr(m,"fit",fit)
    monkeypatch.setattr(m,"evaluate",evaluate)
    x=np.arange(55).reshape(11,5,1)
    assert len(m.folds(x,x))==5


def test_cap_holds_even_for_strong_baseline_and_never_expands():
    rng=np.random.default_rng(207)
    z=rng.normal(size=(40,len(m.METHODS)))
    z[0,0]=-1.
    result=m.decision(np.full(40,9.),z)
    assert result[0,0]<0. and np.all(result[:,0]<=result[:,1])
    assert np.all(m.decision(np.full(40,8.),z)[:,0]<=result[:,0])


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_qgate_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
