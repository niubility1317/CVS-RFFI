import numpy as np
import pytest
from experiments.osr import aligned_deletion_likelihood as runner,deletion_likelihood_verifier as m


def test_matches_explicit_whole_device_omissions():
    rng=np.random.default_rng(212)
    x=rng.normal(size=(6,4,m.WIDTH))
    q=rng.normal(size=(9,m.WIDTH))
    result=m.predictors(m.reference(x),q)
    for i in range(6):
        state=m.views.fit(np.delete(x,i,axis=0))
        z=m.views.likelihood(state,q)[0][:,1:].mean(1)
        energy=np.log(np.exp(z).mean(1))
        np.testing.assert_allclose(result[:,i,0],energy)
        np.testing.assert_allclose(result[:,i,1],z.max(1)-energy)
    x[5]+=4.
    np.testing.assert_allclose(result[:,5],m.predictors(m.reference(x),q)[:,5],atol=1.e-10)


def test_omitted_term_does_not_affect_own_name():
    rng=np.random.default_rng(2122)
    x=rng.normal(size=(17,6,4))
    u,named=m.integrate(x)
    np.testing.assert_allclose(np.exp(u[:,0]),np.exp(named).mean(1))
    x[:,2]+=7.
    y,alt=m.integrate(x)
    np.testing.assert_allclose(alt[:,2],named[:,2])
    assert np.all(y>u)


def test_calibration_pair_counts_and_reference_permutation():
    rng=np.random.default_rng(2123)
    x=rng.normal(size=(6,5,m.WIDTH))
    q=rng.normal(size=(5,m.WIDTH))
    model,r=m.calibration(x)
    assert r["positive"]==150 and r["negative"]==30
    a,b,_=m.contributions(model,q)
    order=rng.permutation(6)
    u,v,_=m.contributions(m.calibration(x[order])[0],q)
    np.testing.assert_allclose(a,u,atol=1.e-9)
    np.testing.assert_allclose(b[:,order],v,atol=1.e-9)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_delete_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
