import numpy as np
import pytest
from experiments.osr import aligned_conditional_birth as runner,conditional_birth_verifier as m


def test_gaussian_factorization_matches_log_density_difference():
    from scipy.stats import multivariate_normal as normal
    rng=np.random.default_rng(206)
    a,b=rng.normal(size=(2,16))
    s=rng.normal(size=(16,12))
    S=s@s.T
    (c,w),stats=m.fit(a,b,S,10)
    lam=stats["shrinkage"]
    V=(1.-lam)*S+lam*np.diag(S.diagonal())
    x=rng.normal(size=(12,16))
    def ratio(j):
        return normal.logpdf(x[:,j],a[j],V[j,j])-normal.logpdf(x[:,j],b[j],V[j,j])
    q=(x-c)@w
    np.testing.assert_allclose(q[:,0],ratio(slice(None))-ratio(slice(0,8)),atol=1.e-9)
    np.testing.assert_allclose(q[:,1],ratio(slice(8,None)),atol=1.e-9)
    np.testing.assert_allclose(q[:,2],q[:,0]+q[:,3],atol=1.e-10)


def test_train_pair_masses_match_arrival_counts():
    one=lambda d,v:np.full((d,5,8),v,dtype=float)
    groups=[(one(30,1),one(25,0),one(150,3)),(one(80,4),one(50,3),one(800,6))]
    p,q,_=m.pooled(groups,0,False)
    np.testing.assert_allclose(p,3.)
    np.testing.assert_allclose(q,2.)
    np.testing.assert_allclose(m.pooled(groups,1,True)[1],5.)


def test_conditional_context_recovers_total_for_each_view():
    rng=np.random.default_rng(23)
    x,e=m.measure(rng.normal(size=(33,*m.INPUT)))
    g=m.gallery(x[:30].reshape(6,5,-1),e[:30].reshape(6,5,-1))
    result=m.context(g,x[30:],e[30:])
    np.testing.assert_allclose(result[:,0,0],m.guard.evaluate(g,x[30:],e[30:])[:,:8],atol=1.e-9)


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
    with pytest.raises(ValueError):
        b.register(iq[30:55],names[6:],ids[30:],space="s",proposals=np.full(25,6))
    assert len(b.names)==6
    b.register(iq[30:55],names[6:],ids[30:],space="s",proposals=np.arange(25)%6)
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_newlr_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
