import numpy as np
import pytest
from scipy.stats import multivariate_t
from experiments.osr import aligned_packet_precision as runner,packet_precision_verifier as m


def test_null_likelihood_matches_marginal_student_and_original_gaussians():
    rng=np.random.default_rng(51)
    v=rng.normal(size=(6,4,57))+rng.normal(size=(6,1,57))
    noise=rng.normal(size=(6,4,3))
    v[:,:,:3]+=10.*(noise-noise.mean(1,keepdims=True))
    model,detail=m.scatter.fit(v)
    x=rng.normal(size=(9,57))
    values,named,prec=m.evaluate(model,x)
    center,basis,models,k=model
    P,M,lam,_,_=models[0]
    q=(x-center)@basis.T@P
    assert 0<detail["active"]<len(lam)
    r,s,t=m.scatter.posterior(lam,k)
    null=multivariate_t.logpdf(q,shape=np.diag(t),df=k-1)
    for i in range(len(v)):
        match=multivariate_t.logpdf(q,loc=r*M[i],shape=np.diag(s),df=k-1)
        np.testing.assert_allclose(named[:,i],match-null,atol=2.e-10)
    gaussian=m.scatter.readout(model,x)[0]
    np.testing.assert_allclose(values[:,4:6],gaussian[:,[1,0]],atol=1.e-9)
    assert (prec>0).all()


def test_extra_noise_outside_support_cannot_affect_internal_scale():
    rng=np.random.default_rng(992)
    v=rng.normal(size=(6,4,59))+rng.normal(size=(6,1,59))
    model,_=m.scatter.fit(v)
    basis=model[1]
    x=rng.normal(size=(7,59))
    g=rng.normal(size=x.shape)
    h=g-(g@basis.T)@basis
    a,_,r=m.evaluate(model,x)
    b,_,s=m.evaluate(model,x+100.*h)
    np.testing.assert_allclose(a[:,:2],b[:,:2],atol=1.e-8)
    np.testing.assert_allclose(r[:,0],s[:,0],atol=1.e-8)
    assert (s[:,1]<r[:,1]).all()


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_ppr_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
