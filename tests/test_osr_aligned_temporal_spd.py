import numpy as np
import pytest
import torch
from experiments.osr import temporal_spd_verifier as m,aligned_temporal_spd as runner


def test_time_covariance_invariance_and_correspondence():
    g=torch.Generator().manual_seed(194)
    x=torch.randn(8,2,136,64,generator=g)
    def result(t):
        y=m.reduce_views(t.flatten(2)).numpy().reshape(2,*m.INPUT)
        m.measure(y)
        return y
    ref=result(x)
    np.testing.assert_allclose(ref,result(x.roll(3,0)),atol=1.e-6)
    np.testing.assert_allclose(ref,result(torch.cat([x[:,:,:72].flip(2),x[:,:,72:]],dim=2)),atol=1.e-6)
    assert not np.allclose(ref,result(x.roll(1,3)))
    assert np.linalg.eigvalsh(ref).min()>-1.e-5
    with pytest.raises(ValueError):
        m.measure(np.zeros_like(ref))


def test_predictive_integral_from_density_ratio():
    from scipy.stats import invwishart
    rng=np.random.default_rng(194)
    a=rng.normal(size=(3,5,4,3))
    z=a@a.swapaxes(-1,-2)/3.
    fit=m.conjugate_prior(z,3,5)
    q=z[1,1]
    p,nu,h,nk,df=fit
    def evidence(A,n):
        I=np.eye(4)
        return invwishart.logpdf(I,df=n,scale=A)-invwishart.logpdf(I,df=n+df,scale=A+df*q)
    actual=m.posterior(fit,q[None])[0]
    for i in range(3):
        expect=(evidence(h[i],nk)-evidence(p[0],nu))/df
        assert actual[i]==pytest.approx(expect,abs=1.e-10)


def test_no_cross_record_covariance_or_permutation_effect():
    rng=np.random.default_rng(194)
    x=rng.normal(size=(31,4,34,24))
    z=x@x.swapaxes(-1,-2)
    z=z*34/z.trace(axis1=-2,axis2=-1)[:,:,None,None]
    X,e=m.measure(z)
    raw=X[:30].reshape(6,5,-1)
    aux=e[:30].reshape(6,5,-1)
    model=m.calibrate(raw,aux)[0]
    ref=m.scores(model,X[-1:],e[-1:])
    batch=m.scores(model,X[-5:],e[-5:])
    np.testing.assert_allclose(batch[-1],ref[0],atol=1.e-9)
    new=m.calibrate(raw[::-1,::-1],aux[::-1,::-1])[0]
    np.testing.assert_allclose(m.scores(new,X[-1:],e[-1:])[:,::-1],ref,atol=1.e-8)


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(194)
    u=rng.normal(size=(57,4,34,20))
    iq=u@u.swapaxes(-1,-2)
    iq=iq*34/iq.trace(axis1=-2,axis2=-1)[:,:,None,None]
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_spd_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
