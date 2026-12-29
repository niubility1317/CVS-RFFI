import numpy as np
import pytest
from experiments.osr import aligned_cross_view as runner,cross_view_verifier as m


def test_cross_view_uses_only_other_views():
    rng=np.random.default_rng(211)
    ell=rng.normal(size=(8,5,6))
    v,b=m.transfer(ell)
    ell[:,1]+=rng.normal(size=(8,6))
    q,c=m.transfer(ell)
    np.testing.assert_allclose(b[:,1],c[:,1],atol=1.e-12)
    assert not np.allclose(v[:,1],q[:,1])


def test_likelihood_ratio_normalization_and_permutation():
    import itertools
    rng=np.random.default_rng(19)
    ell=rng.normal(size=(3,5,5))
    v,b=m.transfer(ell)
    np.testing.assert_allclose(v,m.transfer(ell[:,:,::-1])[0])
    vals=[]
    for p in itertools.permutations(range(5)):
        x=ell.copy()
        x[:,0]=ell[:,0,p]
        vals.append(np.exp(m.transfer(x)[0][:,0]))
    np.testing.assert_allclose(np.mean(vals,axis=0),1.)
    np.testing.assert_allclose(m.transfer(np.zeros((1,5,6)))[0],0.,atol=1.e-12)


def test_support_relabeling_and_replacing_fused_embedding():
    rng=np.random.default_rng(18)
    a=rng.normal(size=(6,4,m.WIDTH))
    q=rng.normal(size=(17,m.WIDTH))
    first=m.statistics(m.fit(a),q)
    p=rng.permutation(6)
    np.testing.assert_allclose(first,m.statistics(m.fit(a[p]),q),atol=1.e-9)
    q[:,:320]=a[0,0,:320]
    np.testing.assert_allclose(first[:,0],m.statistics(m.fit(a),q)[:,0],atol=1.e-9)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_crossview_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
