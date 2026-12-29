import numpy as np
import pytest
from experiments.osr import aligned_entry_cohort as runner,entry_cohort_verifier as m


def test_omitted_device_absent_even_from_shared_scale():
    rng=np.random.default_rng(29)
    a=rng.normal(size=(11,4,m.WIDTH))
    x=rng.normal(size=(9,m.WIDTH))
    p,q=m.evidence(m.reference(a[:6],a[6:]),x,6)
    a[7,:,:600]+=9.
    pp,qq=m.evidence(m.reference(a[:6],a[6:]),x,6)
    np.testing.assert_allclose(q[:,1],qq[:,1],atol=1.e-10)
    np.testing.assert_allclose(p[:,:,:5],pp[:,:,:5],atol=1.e-10)
    assert not np.allclose(p[:,1,5:],pp[:,1,5:])
    np.testing.assert_allclose(p.mean(1),q.mean(1),atol=1.e-12)


def test_paired_estimator_stays_balanced_and_detects_unpaired_data():
    rng=np.random.default_rng(19)
    x=rng.normal(size=(11,5,m.WIDTH))
    p,q=m.episode(x,6,11)[1]
    head,stats=m.learn([(p,q)])
    assert stats["support"]==25 and stats["paired_gap"][:5]==[0.]*5
    assert np.all(np.asarray(stats["separation"])>=-1.e-9)
    assert stats["separation"][0]>=max(stats["separation"][1:])-1.e-9
    with pytest.raises(ValueError):
        m.learn([(p,q[::-1])])


def test_episode_uses_only_completed_cohort():
    a=np.random.default_rng(23).normal(size=(16,5,m.WIDTH))
    block=m.episode(a,6,11)[1]
    a[11:]*=11.
    for before,after in zip(block,m.episode(a,6,11)[1],strict=True):
        np.testing.assert_array_equal(before,after)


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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_entry_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
