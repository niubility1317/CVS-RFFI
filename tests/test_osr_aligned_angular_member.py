import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import check_grad
from experiments.osr import aligned_angular_member as runner,angular_member_verifier as m


@pytest.mark.parametrize("task",["member","label"])
def test_paired_gallery_gradient_and_permutations(task):
    rng=np.random.default_rng(30)
    t=rng.normal(size=(16,7,5))
    y=rng.integers(7,size=16)
    anchor=rng.normal(size=6)
    x=np.r_[rng.normal(size=5),1.7]
    def fn(p):
        return m.angular_loss(p,t,y,anchor,task,.2)
    assert check_grad(lambda p:fn(p)[0],lambda p:fn(p)[1],x)<1.e-5
    perm=rng.permutation(7)
    alt=m.angular_loss(x,t[:,perm],np.argsort(perm)[y],anchor,task,.2)
    assert alt[0]==pytest.approx(fn(x)[0])
    np.testing.assert_allclose(alt[1],fn(x)[1],atol=1.e-10)


def test_partition_and_paired_removal_equal_explicit_subsets():
    for k in [5,10,15,25]:
        w=lambda c:(1.-c*c)**((k-4.)/2.)
        norm=np.exp(m.partition(2.,k)[0])
        mass=quad(lambda c:w(c)*np.exp(2.*np.sqrt(k-1.)*c),-1.,1.)[0]/quad(w,-1.,1.)[0]
        assert norm==pytest.approx(mass,rel=1.e-6)
    r=np.random.default_rng(51)
    t=r.normal(size=(8,6,4))
    y=np.arange(8)%6
    x=np.r_[r.normal(size=4),1.2]
    value=0.
    z=t@x[:-1]
    for i in range(6):
        scores=m.pool(np.delete(z,i,axis=1),x[-1])[0]
        value+=np.where(y==i,np.logaddexp(0.,scores),np.logaddexp(0.,-scores)/5.).mean()/2.
    assert m.angular_loss(x,t,y,x,"member",.2)[0]==pytest.approx(value)
    np.testing.assert_allclose(m.pool(z*2.+5.,x[-1])[0],m.pool(z,x[-1])[0],atol=1.e-10)
    np.testing.assert_allclose(m.pool(np.ones_like(z),1.2)[0],0.,atol=1.e-10)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_angmem_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
