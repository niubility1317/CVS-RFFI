from itertools import permutations
import numpy as np
import pytest
from experiments.osr import aligned_association as runner,association_verifier as m


def test_exact_conditional_variance_and_assignment_equivariance():
    g=np.random.default_rng(202)
    x=g.normal(size=(3,5,5))
    z,local=m.assignment(x)
    values=np.stack([x[:,np.arange(5),p].sum(1) for p in permutations(range(5))])
    np.testing.assert_allclose(z,(x.trace(axis1=1,axis2=2)-values.mean(0))/values.std(0))
    p=g.permutation(5)
    y,l=m.assignment(x[:,p][:,:,p])
    np.testing.assert_allclose(z,y)
    np.testing.assert_allclose(local[:,p],l)


def test_all_distinct_physical_ids_even_when_shot_order_varies_by_device():
    rng=np.random.default_rng(11)
    a,b=rng.normal(size=(2,3,6,5))
    w=m.matching(a,b)
    for i in range(6):
        for j in range(6):
            direct=np.mean([a[:,i,k]*b[:,j,l] for k in range(5) for l in range(5)
                        if (i,k)!=(j,l)],axis=0)
            np.testing.assert_allclose(w[:,i,j],direct)
    a[:,2]=a[:,2,::-1]
    b[:,2]=b[:,2,::-1]
    np.testing.assert_allclose(w,m.matching(a,b),atol=1.e-10)


def test_same_shot_covariance_can_generate_acknowledgement():
    a=np.broadcast_to(np.arange(5.),(3,7,5))
    include=m.assignment(m.matching(a,a,"paired"))[0]
    exclude=m.assignment(m.matching(a,a))[0]
    assert np.all(include>0) and np.all(exclude<0)


def test_entire_device_absent_and_honest_slots(monkeypatch):
    x=np.arange(30).reshape(6,5,1)
    def check(s,e):
        assert s.shape==(5,4,1)
        return s
    def extract(s,q,e):
        assert set(s.ravel()).isdisjoint(q.ravel())
        hits=np.isin(q.ravel()//5,s.ravel()//5)
        return hits[:,None],None
    monkeypatch.setattr(m,"gallery",check)
    monkeypatch.setattr(m,"evaluate",extract)
    pos,neg=m.episodes(x,x)
    assert pos.all() and not neg.any() and len(pos)==150 and len(neg)==30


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_assoc_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
