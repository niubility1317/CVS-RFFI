import numpy as np
import pytest
from experiments.osr import aligned_initial_head as runner,initial_head_verifier as m


def test_phase_consensus_ignores_names_cyclic_order_and_common_offsets():
    rng=np.random.default_rng(208)
    z=rng.normal(size=(30,8,6))
    a=m.statistics(z)
    b=m.statistics(z[:,::-1,::-1]+rng.normal(size=(30,8,1)))
    keep=[0,2,4,5,6,7,8]
    np.testing.assert_allclose(a[:,keep],b[:,keep],atol=1.e-10)
    assert (a[:,0]<=a[:,5]+1.e-12).all() and (a[:,7]<=1.e-10).all()


def test_later_enrollments_are_exactly_untouched():
    rng=np.random.default_rng(1208)
    g=rng.normal(size=(32,26))
    r=rng.normal(size=(32,26,len(m.METHODS)))
    result=m.decision(g,r,np.arange(26)<6)
    assert np.all(result[:,6:]==result[:,6:,1:2])
    assert np.all(result[:,:6,0]<=result[:,:6,1])
    np.testing.assert_array_equal(result[:,:6,0]>=0,result[:,:6,13]>=0)


def test_empirical_floor_keeps_ties_and_is_too_coarse_for_two_percent():
    q=np.arange(30.)[:,None]
    r=m.ranks(q,np.array([[-2.],[0.],[2.],[31.]]))
    np.testing.assert_allclose(r[:,0],np.array([1.,2.,4.,31.])/31.)
    assert np.min(r)>.02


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_firsthead_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
