import numpy as np
import pytest
from scipy.special import expit,softmax
from experiments.osr import aligned_prequential_mix as runner,prequential_mix_verifier as m


def test_mixture_is_probability_average_updates_use_new_device_count():
    r=np.random.default_rng(302)
    z=r.normal(size=(17,5))*30.
    w=softmax(r.normal(size=(4,5)),axis=1)
    np.testing.assert_allclose(expit(m.mixture(z,w)),expit(z)@w.T,atol=1.e-11)
    weights=np.zeros((5,5))
    pos=np.ones((30,5))
    neg=-np.ones((25,5))
    pos[:,0]*=-1.
    neg[:,1]*=-1.
    new,cost=m.update(weights,pos,neg,-neg,5)
    same,_=m.update(weights,np.tile(pos,(2,1)),np.tile(neg,(2,1)),np.tile(-neg,(2,1)),5)
    np.testing.assert_allclose(new,same)
    assert new[0,0]==pytest.approx(new[0,1])
    assert new[0,0]-new[0,2]==pytest.approx(2.5)
    assert new[1,0]<new[1,1] and new[2,0]>new[2,1] and np.all(new[4]==0.)


def test_outer_exclusion_before_any_fit(monkeypatch):
    # Encode class and slot with a unique index that survives a fake feature readout.
    a=np.arange(55).reshape(11,5,1)
    seen=[]
    def learn(v,e):
        assert v.shape==(6,4,1) and np.max(v)<30
        seen.append(v)
        return v
    def forecast(v,x,e):
        assert not np.intersect1d(v,x).size
        return x
    monkeypatch.setattr(m,"learn",learn)
    monkeypatch.setattr(m,"forecast",forecast)
    pos,neg=m.matched(a,a,6)
    assert len(seen)==5
    np.testing.assert_array_equal(np.sort(pos[:,0]),np.arange(30))
    np.testing.assert_array_equal(np.sort(neg[:,0]),np.arange(30,55))


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(186)
    iq=rng.normal(size=(57,*m.INPUT))
    ids=tuple(range(55))
    names=tuple("abcdefghijk")
    b=m.Bank()
    b.register(iq[:30],names[:6],ids[:30],space="s")
    first_scores=m.scores(b.model,*m.measure(iq[-2:]))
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
    np.testing.assert_allclose(raw[:,:6,m.METHODS.index("raw")],first_scores[:,:,m.METHODS.index("raw")],atol=1.e-10)
    np.testing.assert_allclose(raw,m.scores(loaded.model,*m.measure(iq[-2:])),atol=1.e-10)
    base=rng.normal(size=(2,11,len(runner.CONTROL)))
    matrix=runner.fuse(base,raw)
    for j in (0,10):
        for k in m.METHODS:
            u=loaded.verify(iq[-1],names[j],base[-1,j,runner.CONTROL.index("locked_clipped")],space="s",method=k)
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_premix_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
