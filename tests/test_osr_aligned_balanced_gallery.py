import numpy as np
import pytest
from experiments.osr import aligned_balanced_gallery as runner,balanced_gallery_verifier as m


def test_impostor_balance_is_invariant_to_row_and_column_offsets():
    r=np.random.default_rng(202)
    z=r.normal(size=(55,11))
    y=np.tile(np.arange(11),5)
    row=r.normal(size=(55,1))*5.
    bias=r.normal(size=11)*5.
    a,info=m.popularity(z,y)
    b,_=m.popularity(z+row+bias,y)
    assert info["post"]<1.e-9
    np.testing.assert_allclose(a[0],b[0]+bias-bias.mean(),atol=1.e-9)
    t=r.normal(size=(14,11))
    x=m.projected.score(t+a[0],2.)[0]
    np.testing.assert_allclose(x,m.projected.score(t+bias+b[0],2.)[0],atol=1.e-9)


def test_self_scores_do_not_enter_and_equiprobable_scores_need_no_correction():
    r=np.random.default_rng(4)
    y=np.tile(np.arange(6),5)
    z=r.normal(size=(30,6))
    a,_=m.popularity(z,y)
    z[np.arange(len(z)),y]=10_000.
    b,_=m.popularity(z,y)
    np.testing.assert_allclose(a,b)
    c,_=m.popularity(np.ones_like(z),y)
    np.testing.assert_allclose(c,0.,atol=1.e-11)
    with pytest.raises(ValueError):
        m.popularity(z,np.zeros(len(z),dtype=int))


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_bgal_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
