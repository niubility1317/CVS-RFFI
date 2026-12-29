import numpy as np
import pytest
from experiments.osr import aligned_nested_tilt as runner,nested_tilt_verifier as m


def test_tilt_normalizes_outside_mass_and_reversed_signal_is_neutral():
    rng=np.random.default_rng(228)
    q=rng.normal(size=(35,3))
    p=q+np.array([.5,-1.,0.])
    (w,b,*_),stats=m.calibrator(p,q,7)
    assert w[0]>0. and w[1]==pytest.approx(0.) and w[2]==pytest.approx(0.)
    np.testing.assert_allclose(np.exp(w*q-b).mean(0),1.,atol=1.e-11)
    (v,c,*_),_=m.calibrator(3.*p+21.,3.*q+21.,7)
    np.testing.assert_allclose(w*q-b,(3.*q+21.)*v-c,atol=1.e-8)


def test_outer_device_missing_and_slot_disjoint_in_all_inner_fits(monkeypatch):
    n=6
    values=np.arange(n*5).reshape(n,5,1)
    calls=[]
    def inner(x,e):
        assert np.array_equal(x,e)
        assert x.shape==(5,4,1)
        assert len(set(x.ravel()//5))==5 and len(set(x.ravel()%5))==4
        calls.append(x.copy())
        return x
    def readout(state,x,e):
        assert not set(state.ravel())&set(x.ravel())
        return np.broadcast_to(x,(len(x),3)).astype(float)
    monkeypatch.setattr(m,"inner",inner)
    monkeypatch.setattr(m,"readout",readout)
    a,b=m.nested(values,values)
    assert len(calls)==30 and len(a)==150 and len(b)==30
    np.testing.assert_array_equal(np.sort(b[:,0]),np.arange(30))
    for i,ref in enumerate(calls):
        assert b[i,0]//5 not in set(ref.ravel()//5)


def test_five_shot_inner_is_original_pattern_score():
    rng=np.random.default_rng(1)
    x,e=m.measure(rng.normal(size=(32,*m.INPUT)))
    v,r=x[:30].reshape(6,5,-1),e[:30].reshape(6,5,-1)
    model=m.inner(v,r)
    data=m.readout(model,x[-2:],e[-2:])
    old=m.pattern.calibrate(v,r)[0]
    raw=m.pattern.scores(old,x[-2:],e[-2:])
    for j,k in enumerate(("raw","raw_sparse","raw_iso")):
        np.testing.assert_allclose(data[:,j],raw[:,0,m.pattern.METHODS.index(k)],atol=1.e-10)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_ntilt_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")


def test_bracket_returns_boundary_or_interior_stationary_point():
    c=np.linspace(.25,.92,40)
    ok=np.ones(40,dtype=bool)
    assert m.bracket_shift(-c,ok,9,10)==0.
    alpha=m.bracket_shift(c,ok,9,10)
    radius,lw=m.direction.radial(9)
    term=radius*c[:,None]
    derivative=alpha/10.-np.mean((m.softmax(lw+alpha*term,axis=1)*term).sum(1)-alpha)
    assert alpha>0 and abs(derivative)<1.e-10
    assert alpha==pytest.approx(m.pattern.conditional_shift(c,ok,9,10),abs=1.e-6)
