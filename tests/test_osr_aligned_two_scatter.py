import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.stats import multivariate_normal
from experiments.osr import aligned_two_scatter as runner,two_scatter_verifier as m


def test_native_dimension_excludes_padding_before_normalization():
    r=np.random.default_rng(21)
    x=r.normal(size=(3,m.WIDTH))
    v=x[:,:m.NATIVE].reshape(3,8,320)
    a=m.native(x)
    assert a.shape==(3,2144)
    for j,w in enumerate((320,192,320,320,320,224,224,224)):
        v[:,j,w:]=0.
    np.testing.assert_allclose(m.native(x),a,atol=1.e-12)
    np.testing.assert_allclose(np.linalg.norm(a,axis=1),1.,atol=1.e-12)


def test_thin_space_and_unseen_energy_agree_with_dense_predictive_gaussians():
    r=np.random.default_rng(93)
    n,k,d=6,4,37
    x=r.normal(size=(n,1,d))*1.4+r.normal(size=(n,k,d))
    probes=r.normal(size=(11,d))
    model,diag=m.fit(x)
    z=x-x.mean((0,1))
    a=z.mean(1)
    noise=(z-a[:,None]).reshape(n*k,d)
    rw,rc=diag["within"],diag["total"]
    W=noise.T@noise/(n*(k-1))
    C=a.T@a/(n-1)
    W=(1-rw)*W+np.eye(d)*np.trace(W)*rw/d
    C=(1-rc)*C+np.eye(d)*np.trace(C)*rc/d
    val,U=eigh(C-W/k,W)
    B=(W@U*np.maximum(val,0.))@U.T@W
    gain=np.linalg.solve(B+W/k,B)
    known=W+B-B@gain
    q=probes-x.mean((0,1))
    reference=multivariate_normal.logpdf(q,cov=W+B)
    expected=np.stack([multivariate_normal.logpdf(q,mean=s@gain,cov=known)-reference for s in a],axis=1)
    got=m.readout(model,probes)[1]
    assert diag["outside"]>0. and diag["rank"]<d
    np.testing.assert_allclose(got,expected,rtol=1.e-9,atol=1.e-8)


def test_score_invariant_under_rotation_permutation_and_common_translation():
    r=np.random.default_rng(224)
    v=r.normal(size=(7,4,15))
    x=r.normal(size=(9,15))
    p=r.permutation(len(v))
    U=np.linalg.qr(r.normal(size=(15,15)))[0]
    a,b=m.readout(m.fit(v)[0],x)
    shifted,who=m.readout(m.fit(v[p]@U+7.)[0],x@U+7.)
    np.testing.assert_allclose(a,shifted,atol=1.e-9)
    np.testing.assert_allclose(b[:,p],who,atol=1.e-9)
    zero=m.readout(m.fit(np.zeros_like(v))[0],x)
    np.testing.assert_allclose(zero[0],0.,atol=1.e-9)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_twosc_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
