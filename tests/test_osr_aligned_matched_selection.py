import numpy as np
import pytest
from experiments.osr import aligned_matched_selection as runner,matched_selection_verifier as m


def test_selection_is_independent_of_held_view_and_exchangeable_in_names():
    rng=np.random.default_rng(214)
    a=rng.normal(size=(19,5,6))
    x,t,r,z=m.select(a)
    for v in range(5):
        j=np.delete(a,v,axis=1).sum(1).argmax(1)
        np.testing.assert_allclose(t[:,v],z[np.arange(len(a)),v,j])
    p=m.select(a[:,:,rng.permutation(6)])
    np.testing.assert_allclose(t,p[1],atol=1.e-10)
    np.testing.assert_allclose(x,p[0],atol=1.e-10)


def test_actual_incoming_rows_do_not_change_earlier_statistics():
    rng=np.random.default_rng(44)
    x,e=m.measure(rng.normal(size=(55,*m.INPUT)))
    x,e=x.reshape(11,5,-1),e.reshape(11,5,-1)
    (_,mu,s),t=m.episode(x,e,6,11)
    x[6:,:,:200]*=-1
    (_,mu2,s2),b=m.episode(x,e,6,11)
    np.testing.assert_array_equal(mu,mu2)
    np.testing.assert_array_equal(s,s2)
    np.testing.assert_array_equal(t[0],b[0])
    assert not np.allclose(t[1],b[1])


def test_conditioned_statistic_is_joint_minus_reference():
    rng=np.random.default_rng(8)
    trials=[(rng.normal(size=(30,13)),rng.normal(size=(25,13)),rng.normal(size=(30,13)))]
    h=m.estimate(trials)[0]
    z=m.evaluate((h,h,h),rng.normal(size=(24,13)))
    np.testing.assert_allclose(z[:,2]-z[:,3],z[:,0],atol=1.e-9)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_matchedsel_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
