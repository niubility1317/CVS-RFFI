from itertools import combinations
import numpy as np
import pytest
from experiments.osr import aligned_support_span as runner,support_span_verifier as m


def test_between_scatter_equals_average_independent_cross_products():
    # For each device pair, the two estimates use different shots for either device.
    rng=np.random.default_rng(210)
    a=rng.normal(size=(6,4,40))
    (mu,q,C,*_),_=m.fit(a)
    n,k,d=a.shape
    value=np.zeros((d,d))
    for i,j in combinations(range(n),2):
        left=[]; right=[]
        for r in range(k):
            for s in range(k):
                left.append(a[i,r]-a[j,s])
                right.append(np.delete(a[i],r,axis=0).mean(0)-np.delete(a[j],s,axis=0).mean(0))
        value+=np.array(left).T@np.array(right)/(k*k*n*n)
    np.testing.assert_allclose(q@C@q.T,value,atol=2.e-12)


def test_no_support_noise_returns_ordinary_directions():
    rng=np.random.default_rng(211)
    x=np.repeat(rng.normal(size=(6,1,33)),4,axis=1)
    model,stats=m.fit(x)
    assert stats["correction"]<1.e-20 and stats["positive"]==5
    out=m.values(model,rng.normal(size=(11,33)))
    np.testing.assert_allclose(out[:,0],out[:,1],atol=1.e-10)


def test_invariant_to_support_permutations_and_class_names():
    rng=np.random.default_rng(12)
    x=rng.normal(size=(6,4,45))
    q=rng.normal(size=(21,45))
    repeat=np.stack([v[rng.permutation(4)] for v in x[::-1]])
    first,stats=m.fit(x)
    assert stats["positive"]<=5
    np.testing.assert_allclose(m.values(first,q),m.values(m.fit(repeat)[0],q),atol=1.e-9)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_sspan_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
