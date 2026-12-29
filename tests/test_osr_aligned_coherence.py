import numpy as np
import pytest
from experiments.osr import coherence_verifier as m,aligned_coherence as runner


def test_basis_and_control_for_noise_power():
    from scipy.special import digamma
    V=m.MODES
    np.testing.assert_allclose(V.T@V,np.eye(6),atol=1.e-12)
    np.testing.assert_allclose(V.T@np.column_stack((np.ones(8),np.arange(8))),0.,atol=1.e-12)
    rng=np.random.default_rng(186)
    y=1.+.02*(rng.normal(size=(3500,8,12))+1j*rng.normal(size=(3500,8,12)))
    x,_=m.summarize(y)
    for k,d in enumerate((2,4)):
        ref=digamma(d/2)-digamma(11*d)+np.log(22)
        np.testing.assert_allclose(x[:,[k,k+2]].mean(0),ref,atol=.06)


def test_common_phase_vs_amplitude_and_scale():
    rng=np.random.default_rng(186)
    y=1.+.01*(rng.normal(size=(12,8,12))+1j*rng.normal(size=(12,8,12)))
    shift=.15*m.MODES[:,0][None,:,None]
    x,q=m.summarize(y)
    ph=m.summarize(y+1j*shift)[0]
    amp=m.summarize(y+shift)[0]
    assert np.mean(ph[:,0]-x[:,0])>4 and np.mean(amp[:,2]-x[:,2])>4
    assert np.max(abs(ph[:,1]-x[:,1]))<.03 and np.max(abs(amp[:,3]-x[:,3]))<.03
    a,r=m.summarize(y*(2.+3j))
    np.testing.assert_allclose(a,x,atol=1.e-10)
    np.testing.assert_allclose(r,q,atol=1.e-10)


def test_nuisance_slope_and_no_identity():
    rng=np.random.default_rng(186)
    x=rng.normal(size=(11,5,4))
    q=rng.normal(size=(11,5,2))
    np.testing.assert_allclose(m.nuisance(x,q),m.nuisance(x+rng.normal(size=(11,1,4)),q))
    z=np.tile(x[0],(11,1,1))
    np.testing.assert_allclose(m.evidence(m.fit_groups(z),x[:,0]),0.,atol=1.e-12)
    with pytest.raises(ValueError):
        m.measure(np.zeros((3,2,256)))


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(186)
    iq=rng.normal(size=(57,2,256))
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_coherence_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
