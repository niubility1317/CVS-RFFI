import numpy as np
import pytest
from experiments.osr import envelope_memory_verifier as m,aligned_envelope_memory as runner


def test_field_reference_and_local_identifiability():
    from experiments.osr.tangent import cubic
    np.testing.assert_allclose(m.DESIGN[2,20:],cubic(m.TAIL[:,None]-m.LAGS,True),atol=2.e-13)
    base=np.zeros(11,complex)
    base[5]=1.
    h=m.CHANNEL@m.X@base
    projected=m.DESIGN@h
    y=projected[0]
    np.testing.assert_allclose(m.decompose(y[None,:])[0],0.,atol=1.e-9)
    scale=1.e-7
    signals=y[None]+scale*(1.+1j)*projected[1:]
    x,e=m.decompose(signals)
    np.testing.assert_allclose(m.complex_coefficients(x)[:,:8]/scale,np.eye(8)*(1.+1j),atol=.001)
    assert np.isfinite(e).all() and (e>0.).all()


def test_gain_and_preamble_carrier_invariance():
    rng=np.random.default_rng(187)
    y=rng.normal(size=(5,256))+1j*rng.normal(size=(5,256))
    y[:,20:180]+=np.tile(y[:,:20]*4.,8)
    s=y*(2.+1j)*np.exp(1j*.003*np.arange(256))
    def raw(a):
        return m.measure(np.stack((a.real,a.imag),axis=1))
    for u,v in zip(raw(y),raw(s),strict=True):
        np.testing.assert_allclose(u,v,rtol=1.e-8,atol=1.e-9)
    with pytest.raises(ValueError):
        raw(np.zeros_like(y))


def test_complex_variance_and_student_density():
    from scipy.stats import multivariate_t
    rng=np.random.default_rng(187)
    z=(rng.normal(size=(6,5,11))+1j*rng.normal(size=(6,5,11)))*.1+np.arange(6)[:,None,None]
    e=np.full(z.shape,.01)
    head=m.fit(z,e,True)
    mu,c,f,b,t=head
    obs=z[:2,0,:];err=e[:2,0,:]
    scores=m.predict(head,obs,err)
    def density(x,y,v):
        return multivariate_t.logpdf([x.real,x.imag],loc=[y.real,y.imag],shape=np.eye(2)*v/4.,df=4)
    for k in range(11):
        v=f[k]+err[0,k]
        np.testing.assert_allclose(scores[0,3,k],density(obs[0,k],c[3,k],v+t[3,k])-density(obs[0,k],mu[k],v+b[k]))


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(187)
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_gmp_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
