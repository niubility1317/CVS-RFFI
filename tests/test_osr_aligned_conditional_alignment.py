import numpy as np
import pytest
from experiments.osr import aligned_conditional_alignment as runner,conditional_alignment_verifier as m


def test_clock_projection_eliminates_linear_effect_and_shot_order():
    rng=np.random.default_rng(35)
    x=rng.normal(size=(12,6,5,5))
    f=rng.normal(size=x.shape[:3])
    a,b=m.pairs(x,f)
    perturbed=x+f[:,:,:,None]*rng.normal(size=(1,6,1,5))*2
    c,d=m.pairs(perturbed,f)
    np.testing.assert_allclose(c,a,atol=1.e-10)
    assert not np.allclose(d,b)
    order=[4,0,3,1,2]
    np.testing.assert_allclose(m.pairs(x[:,:,order],f[:,:,order])[0],a,atol=1.e-10)
    p,q=m.pairs(x,np.ones_like(f))
    np.testing.assert_allclose(p,q,atol=1.e-10)


def test_history_clock_calibration_and_conditional_covariance():
    rng=np.random.default_rng(36)
    x,e=m.measure(rng.normal(size=(30,*m.INPUT)))
    x,e=x.reshape(6,5,-1),e.reshape(6,5,-1)
    p,q=m.train(x,e)
    a,b=m.guard.training(x,e)
    np.testing.assert_allclose(a[:,:8],p[:,:8])
    np.testing.assert_allclose(b[:,:8],q[:,:8])
    (_,w),stats=m.coefficients(p,q,6)
    expected=m.guard.weights(a,b,6)[0][1][:8,0]
    np.testing.assert_allclose(w[:8,-1],expected,atol=1.e-10)
    assert stats['cross_norm']<1.e-9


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_withinpair_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
