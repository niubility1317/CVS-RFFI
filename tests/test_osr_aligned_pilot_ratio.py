import numpy as np
import pytest
from experiments.osr import pilot_ratio_verifier as m,aligned_pilot_ratio as runner
from experiments.osr.tangent import ideal


def synthetic(count):
    rng=np.random.default_rng(195)
    ts=np.arange(256)
    h=rng.normal(size=(count,4))+1j*rng.normal(size=(count,4))
    src=np.where(ts[None]<200,ideal(ts[None]-np.arange(4)[:,None],False),ideal(ts[None]-np.arange(4)[:,None],True))
    y=h@src+.08*(rng.normal(size=(count,256))+1j*rng.normal(size=(count,256)))
    return np.stack((y.real,y.imag),axis=1)


def test_short_to_long_in_the_noiseless_model():
    ts=np.arange(256)
    z=np.where(ts<200,ideal(ts,False),ideal(ts,True))
    x,e=m.measure(np.stack((z.real,z.imag))[None])
    h,y=m.observed(x)
    np.testing.assert_allclose(h,1.,atol=1.e-11)
    np.testing.assert_allclose(y[0],m.B[:,list(m.TAPS).index(0)],atol=1.e-11)
    np.testing.assert_allclose(m.PROJECT@m.F[:,~m.COMMON],0.,atol=1.e-12)
    np.testing.assert_allclose(y@m.PROJECT.T,h@m.FIXED.T,atol=1.e-11)
    assert np.linalg.norm(m.PROJECT@m.F[:,m.COMMON],2)<.002


def test_all_taps_respect_actual_field_boundary_and_padded_tail():
    times=np.arange(256)
    protocol=np.where(times<200,ideal(times,False),ideal(times,True))
    for i,lag in enumerate(m.TAPS):
        observed=m.TIME-lag
        assert observed.min()>=200 and observed.max()<256
        np.testing.assert_allclose(m.B[:,i],protocol[observed],atol=1.e-12)


def test_channel_conditional_is_identical_to_tap_posterior():
    rng=np.random.default_rng(195)
    power=rng.exponential(.05,size=len(m.TAPS))
    h=rng.normal(size=(5,12))+1j*rng.normal(size=(5,12))
    noise=np.linspace(.02,.8,5)
    mean,tone,C,_=m.conditional(h,noise,power)
    for j,s in enumerate(noise):
        post=np.linalg.inv(np.diag(1./power)+m.A.conj().T@m.A/(m.RATIO*s))
        taps=post@m.A.conj().T@h[j]/(m.RATIO*s)
        np.testing.assert_allclose(mean[j],m.B@taps,atol=1.e-10)
        np.testing.assert_allclose(tone[j],m.A@taps,atol=1.e-10)
        np.testing.assert_allclose(C[j],m.B@post@m.B.conj().T+s*np.eye(48),atol=1.e-10)


def test_complex_gain_nuisance_and_record_independence():
    rng=np.random.default_rng(195)
    v=rng.normal(size=(4,48,14))+1j*rng.normal(size=(4,48,14))
    original=m.eliminate(v)
    v[:,:,1]+=(.32-.4j)*v[:,:,0]
    for a,b in zip(original,m.eliminate(v),strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-10)
    obs=synthetic(12)
    a,b=m.measure(obs)
    power=m.profile(a,b,4)
    full=m.systems(a,b,power)
    for (H,z),(h,y) in zip(full,m.systems(a[:1],b[:1],power),strict=True):
        np.testing.assert_allclose(H[:1],h,atol=1.e-9)
        np.testing.assert_allclose(z[:1],y,atol=1.e-9)


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(195)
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_pilot_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
