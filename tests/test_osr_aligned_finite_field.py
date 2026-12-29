import numpy as np
import pytest
from experiments.osr import finite_field_verifier as m,aligned_finite_field as runner
from experiments.osr.tangent import ideal


def synthetic(count):
    rng=np.random.default_rng(195)
    ts=np.arange(256)
    h=rng.normal(size=(count,4))+1j*rng.normal(size=(count,4))
    src=np.where(ts[None]<200,ideal(ts[None]-np.arange(4)[:,None],False),ideal(ts[None]-np.arange(4)[:,None],True))
    y=h@src+.08*(rng.normal(size=(count,256))+1j*rng.normal(size=(count,256)))
    return np.stack((y.real,y.imag),axis=1)


def test_transition_and_padded_response_for_all_twenty_taps():
    time=np.arange(256)
    source=np.where(time<200,ideal(time,False),ideal(time,True))
    extended=np.r_[source,np.zeros(24)]
    for i,k in enumerate(m.TAPS):
        indices=m.TIME-k
        np.testing.assert_allclose(extended[indices],m.B[:,i],atol=1.e-11)
        np.testing.assert_array_equal(m.MASK[:,i],(indices>=200)&(indices<256))
        D=m.G*m.A[:,i]*m.MASK[:,i,None]
        direct=np.exp(2j*np.pi/80*(indices[:,None]-240)*m.COMMON)*m.pilot.LONG_COEF[m.pilot.COMMON]
        np.testing.assert_allclose(D,direct*m.MASK[:,i,None],atol=1.e-12)
    assert np.all(m.MASK[10:47])
    assert not np.all(m.MASK[[9,47]])


def test_overlap_system_replicates_protected_window():
    iq=synthetic(30)
    x,e=m.measure(iq)
    u,v=m.pilot.measure(iq)
    h=m.observed(x)[0]
    p=m.profile(h,e[:,0],6,True)
    old=m.pilot.profile(u,v,6)
    np.testing.assert_allclose(p[abs(m.TAPS)<=4],old)
    now=m.systems(x,e,(m.profile(h,e[:,0],6,False),p))
    prev=m.pilot.systems(u,v,old)
    for a,b in zip(now["previous"],prev[0],strict=True):
        np.testing.assert_allclose(a,b,rtol=1.e-8,atol=1.e-8)


def test_closed_form_posterior_matches_explicit_masked_sum():
    rng=np.random.default_rng(196)
    power=rng.exponential(.05,size=20)
    h=rng.normal(size=(2,12))+1j*rng.normal(size=(2,12))
    e=np.array([.15,.30])
    mean,long,D,C=m.prediction(h,e,power)
    for i,s in enumerate(e):
        post=np.linalg.inv(np.diag(1./power)+m.A.conj().T@m.A/(m.pilot.RATIO*s))
        taps=post@m.A.conj().T@h[i]/(m.pilot.RATIO*s)
        np.testing.assert_allclose(mean[i],m.B@taps,atol=1.e-12)
        np.testing.assert_allclose(long[i],m.LONG@taps,atol=1.e-12)
        np.testing.assert_allclose(C[i],m.B@post@m.B.conj().T+s*np.eye(56),atol=1.e-12)
        for q in (0,8,29,55):
            keep=m.MASK[q]
            np.testing.assert_allclose(D[i,q],m.G[q]*(m.A[:,keep]@taps[keep]),atol=1.e-12)


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(196)
    iq=synthetic(57)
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_finite_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
