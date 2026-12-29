from itertools import permutations,product
import numpy as np
import pytest
from experiments.osr import aligned_within_clock as runner,within_clock_verifier as m
from experiments.osr import association_verifier as previous


def test_within_device_permutation_reference_uses_slots_not_identity_labels():
    a,b=np.random.default_rng(203).normal(size=(2,5,2,3))
    def sample(i,j):
        return (a[:,0]*b[:,0,i]).sum(1)+(a[:,1]*b[:,1,j]).sum(1)
    values=np.stack([sample(i,j) for i,j in product(permutations(range(3)),repeat=2)])
    np.testing.assert_allclose(m.within(a,b),((a*b).sum((1,2))-values.mean(0))/values.std(0))
    np.testing.assert_allclose(m.within(a,b*0+1),0.)


def test_clock_variation_and_noise_do_not_alias_when_one_is_constant():
    rng=np.random.default_rng(2031)
    x=rng.normal(size=(3,1))
    e=rng.uniform(.01,.1,size=(3,1))
    f=rng.normal(size=(6,5))
    r=rng.uniform(.01,.1,size=(6,5))
    a=rng.normal(size=(3,6,5))
    b,_,t,u=m.clock_terms(x,e,f,np.broadcast_to(r[:,:1],r.shape),0.)
    np.testing.assert_allclose(m.within(a,b),m.within(a,t))
    np.testing.assert_allclose(m.within(a,u),0.,atol=1.e-10)
    b,_,t,u=m.clock_terms(x,e,np.broadcast_to(f[:,:1],f.shape),r,0.)
    np.testing.assert_allclose(m.within(a,b),m.within(a,u))
    np.testing.assert_allclose(m.within(a,t),0.,atol=1.e-10)


def test_reference_assignment_and_two_component_efficiency():
    rng=np.random.default_rng(12)
    v,e=m.measure(rng.normal(size=(33,*m.INPUT)))
    g=m.gallery(v[:30].reshape(6,5,-1),e[:30].reshape(6,5,-1))
    z=m.evaluate(g,v[30:],e[30:])
    old,_=previous.evaluate(g,v[30:],e[30:])
    np.testing.assert_allclose(z[:,[5,6]],old[:,[2,1]])
    np.testing.assert_allclose(z[:,0],z[:,3]+z[:,4])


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_within_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
