import numpy as np
import pytest
from experiments.osr import aligned_prequential as runner,prequential_verifier as m


def test_prequential_episode_excludes_support_slot_and_whole_arrivals(monkeypatch):
    calls=[]
    def fake(x,e):
        calls.append(set(x[...,0].flatten()))
        return None,range(4)
    def readout(model,x,e):
        assert set(x[:,0]).isdisjoint(calls[-1])
        return np.arange(len(x)*6*4).reshape(len(x),6,4)*.01
    monkeypatch.setattr(m,"gallery",fake)
    monkeypatch.setattr(m,"evaluate",readout)
    x=np.arange(80).reshape(16,5,1)
    a,b,c=m.episode(x,x,6,11)
    assert len(calls)==5 and all(len(v)==24 and max(v)<30 for v in calls)
    assert a.shape==c.shape==(30,7) and b.shape==(25,7)


def test_affine_monotonicity_and_no_history():
    q=np.linspace(-2.,2.,15)[:,None]*np.ones(7)
    a=np.array([np.full(7,-1.5),np.full(7,1.25)])
    fit=(np.zeros(7),np.ones(7),a,a,a)
    s=m.evidence(fit,q)
    np.testing.assert_allclose(s[:,0],(q[:,0]+.75)*1.2)
    assert s.shape==(len(q),len(m.METHODS))
    assert (np.diff(s[:,0])>0).all()
    a[0]=1
    s=m.evidence(fit,q)
    assert np.all(s[:,0]==0) and (np.diff(s[:,m.METHODS.index("signed")])<0).all()
    a[0]=0
    assert not m.evidence(fit,q)[:,0].any()


def test_original_member_and_current_summary_match_pair_ratio():
    x=np.random.default_rng(201).normal(size=(23,11,4))
    v=m.statistics(x)
    np.testing.assert_allclose(v[:,0],np.log(np.exp(x[:,:,0]).mean(axis=1)))
    np.testing.assert_allclose(v[:,5],np.log(np.sort(np.exp(x[:,:,0]),axis=1)[:,:10].mean(axis=1)))
    np.testing.assert_allclose(v[:,4]-v[:,5],v[:,6])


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_episode_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
