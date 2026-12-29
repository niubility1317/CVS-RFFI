import numpy as np
import pytest
from experiments.osr import aligned_joint_history as runner,joint_history_verifier as m


def test_pairing_does_not_invent_veto_from_opposite_times():
    g=np.array([[-3.,2.],[1.,3.]])
    z=np.zeros((2,2,6))
    z[:,:,0]=[[4.,2.],[-1.,3.]]
    a=m.fold(g,z)
    np.testing.assert_allclose(a[:,:2],[[0.,-4.],[4.,4.]])
    np.testing.assert_allclose(m.fold(g[1:],z[1:])[:,:2],[[0.,0.],[6.,6.]])


def test_tight_envelope_all_prefixes_by_enrollment():
    r=np.random.default_rng(30)
    g=r.normal(size=(4,281))
    z=r.normal(size=(4,281,6))
    z[0]=0.
    for first in range(4):
        last=np.inf
        for t in range(first,4):
            joint,split,old,_,_,now=m.fold(g[first:t+1],z[first:t+1]).T[:6]
            assert np.all(split<=joint) and np.all(joint<=now)
            np.testing.assert_allclose(joint,np.minimum(last,now))
            last=joint
            if first==t==0:
                np.testing.assert_allclose(old,joint)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_history_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
