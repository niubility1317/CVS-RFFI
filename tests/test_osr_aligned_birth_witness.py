from itertools import permutations,product
import numpy as np
import pytest
from experiments.osr import aligned_birth_witness as runner,birth_witness_verifier as m


def test_residual_is_orthogonal_to_gallery_sum_under_permutation():
    rng=np.random.default_rng(55)
    x=rng.normal(size=(1,3,3,2))
    y=rng.normal(size=(1,3,3))
    variants=np.array([[y[0,i,list(p)] for i,p in enumerate(row)]
                       for row in product(permutations(range(3)),repeat=3)])
    parts=m.projection(np.repeat(x,len(variants),axis=0),variants)
    total=parts[:,:,2,:].sum(1)
    np.testing.assert_allclose(parts[:,:,0,:].var(0),1.,atol=1.e-10)
    np.testing.assert_allclose((parts[:,:,0,:]*total[:,None,:]).mean(0),0.,atol=1.e-10)
    np.testing.assert_allclose((parts[:,:,3,:]**2).sum(1),1.,atol=1.e-10)


def test_no_variation_no_witness():
    assert not m.projection(np.ones((2,6,5,8)),np.ones((2,6,5))).any()


def test_names_are_frozen_at_birth_even_when_more_appear(monkeypatch):
    rng=np.random.default_rng(9)
    s=[(n,n,None,None) for n in m.STAGES]
    coeff=[[(rng.normal(size=(4,8)),rng.normal(size=(4,8))) for k in range(3)] for n in m.STAGES[1:]]
    monkeypatch.setattr(m,"observe",lambda g,x,e: np.full((len(x),g,4,8),g))
    x=rng.normal(size=(3,8))
    before=m.extra(s[:3],coeff[:2],x,None)
    after=m.extra(s,coeff,x,None)
    assert not before[:,:6].any()
    np.testing.assert_array_equal(before,after[:,:16])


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_birthx_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
