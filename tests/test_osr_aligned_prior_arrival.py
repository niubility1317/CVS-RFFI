import numpy as np
import pytest
from experiments.osr import aligned_prior_arrival as runner,prior_arrival_verifier as m


def test_reenroll_old_gallery_reproduces_predictive_mass_and_preserves_old_statistics():
    rng=np.random.default_rng(103)
    v=rng.normal(size=(6,5,61))+rng.normal(size=(6,1,61))
    q=rng.normal(size=(9,61))
    pop,detail=m.scatter.fit(v)
    new=m.center_state(pop,v)
    assert np.linalg.norm(new[1])<1.e-7
    scores,prior=m.predict(pop,new,q)
    out=m.pool(scores,prior,6)
    original=m.robust.evaluate(pop,q)[0]
    np.testing.assert_allclose(out[:,1],original[:,3],atol=1.e-8)
    np.testing.assert_allclose(out[:,3],original[:,0],atol=1.e-8)
    np.testing.assert_allclose(prior,original[:,3],atol=1.e-8)
    np.testing.assert_allclose(out[:,[2,5]],0.,atol=1.e-8)


def test_deleted_new_name_never_changes_the_others_and_orthogonal_mean_is_retained():
    rng=np.random.default_rng(4812)
    pop,detail=m.scatter.fit(rng.normal(size=(6,5,83))+rng.normal(size=(6,1,83)))
    q=rng.normal(size=(11,83))
    v=rng.normal(size=(5,4,83))
    a,p=m.predict(pop,m.center_state(pop,v),q)
    b,r=m.predict(pop,m.center_state(pop,v[1:]),q)
    for x,y in zip(a,b):
        np.testing.assert_allclose(x[:,1:],y,atol=1.e-9)
    np.testing.assert_allclose(p,r,atol=1.e-9)
    assert np.max(np.ptp(a[-1],axis=1))>1.e-3
    (_,w),log=m.calibrate_batch(pop,rng.normal(size=(5,5,83)),6)
    assert abs(w[-1])<1.e-8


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_arrivalp_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
