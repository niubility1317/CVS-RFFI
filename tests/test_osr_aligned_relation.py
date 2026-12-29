import numpy as np
import pytest
from experiments.osr import aligned_relation as runner,relation_verifier as m


def test_second_order_kernel_has_expected_inner_product():
    a,b=np.random.default_rng(200).normal(size=(2,20))
    q=a@b/20
    assert m.design(a,"both")@m.design(b,"both")==pytest.approx((q+q**2)/2.)
    assert m.design(a,"quadratic")@m.design(b,"quadratic")==pytest.approx(q**2)


def test_equal_prior_solution_and_identity_permutation():
    rng=np.random.default_rng(9)
    t=rng.normal(size=(30,6,len(m.FIELDS)))
    y=np.tile(np.arange(6),5)
    t[np.arange(len(y)),y,0]+=2
    w,a=m.fit(t,y)
    assert a["positive"]>0 and abs(a["positive"]+a["negative"])<1.e-10 and a["stationarity"]<1.e-10
    p=rng.permutation(6)
    b=m.fit(t[:,p],np.argsort(p)[y])[0]
    np.testing.assert_allclose(m.ratios(b,t[:,p]),m.ratios(w,t)[:,p],atol=1.e-10)
    assert np.max(abs(m.ratios(w,t)))<=np.log(7.)+1.e-10


def test_mixture_excludes_only_the_named_class_and_uses_equal_gallery_mass():
    x=np.random.default_rng(5).normal(size=(7,6))
    data=m.compose(dict.fromkeys((*m.INDICES,"linear","quadratic"),x))
    for i in range(6):
        np.testing.assert_allclose(np.exp(data[:,i,0]),np.exp(x).mean(1))
        np.testing.assert_allclose(np.exp(data[:,i,6]),np.exp(np.delete(x,i,axis=1)).mean(1))
    assert data.shape==(7,6,len(m.METHODS))


def test_registry_rejects_wrong_shapes_and_skipped_stage():
    with pytest.raises(ValueError):
        m.measure(np.ones((4,2,256)))
    with pytest.raises(ValueError):
        m.Bank().register(np.zeros((55,*m.INPUT)),tuple(range(11)),tuple(range(55)),space="s")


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_relation_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
