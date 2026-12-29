import numpy as np
import pytest
from experiments.osr import aligned_set_logistic as runner,set_logistic_verifier as m


@pytest.mark.parametrize("mode",("binary","set"))
def test_loss_and_every_coordinate_of_gradient(mode):
    rng=np.random.default_rng(22)
    v=rng.normal(size=(11,6,4))
    v[:,:,-1]=1.
    y=rng.integers(0,6,size=11)
    theta=np.array([.3,.4,-2.,1.])
    val=lambda a:m.value_gradient(a,v,y,mode,.07)
    f,g=val(theta)
    step=np.eye(4)*1.e-5
    check=[(val(theta+t)[0]-val(theta-t)[0])/(2.e-5) for t in step]
    np.testing.assert_allclose(g,check,atol=1.e-8)
    np.testing.assert_allclose(val(theta*0)[0],np.log(2.))
    assert np.isfinite(f)


def test_set_loss_is_literal_binary_cross_entropy_after_each_equal_size_omission():
    rng=np.random.default_rng(3)
    v=rng.normal(size=(6,6,3))
    w=np.array([1.,-.3,.6])
    val,_=m.value_gradient(w,v,np.arange(6),"set",0.)
    scores=v@w
    losses=[]
    for j,row in enumerate(scores):
        u=np.array([np.log(np.exp(np.delete(row,k)).mean()) for k in range(6)])
        losses.append(.5*(np.logaddexp(0.,u[j])+np.logaddexp(0.,-np.delete(u,j)).mean()))
    np.testing.assert_allclose(val,np.mean(losses),atol=1.e-10)


def test_an_omitted_device_cannot_change_comparisons_of_remaining_names():
    rng=np.random.default_rng(31)
    x,e=m.measure(rng.normal(size=(40,*m.INPUT)))
    v=x[:30].reshape(6,5,-1)
    t=e[:30].reshape(6,5,-1)
    before=m.comparisons(m.reference(v,t),x[-3:],e[-3:])
    after=m.comparisons(m.reference(v[1:],t[1:]),x[-3:],e[-3:])
    np.testing.assert_allclose(before[:,1:],after,atol=1.e-10)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_setlog_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
