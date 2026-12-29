from types import SimpleNamespace
import numpy as np
import pytest
from experiments.osr import aligned_arrival_errors as runner,arrival_errors_verifier as m,enrollment_errors as replay


def test_disagreeing_groups_do_not_amend_base():
    x=np.array([-4.,2.,1.,0.,-1.])
    y=np.array([-3.,5.,-3.,4.,2.])
    np.testing.assert_array_equal(m.consensus(x,y),[-3.,2.,0.,0.,0.])


def test_incoming_queries_are_exactly_the_current_approved_block(monkeypatch):
    rng=np.random.default_rng(213)
    f=rng.normal(size=(55,3,320))
    prior=SimpleNamespace(names=tuple(range(6)),ids=tuple(range(30)),space="a")
    current=SimpleNamespace(names=tuple(range(11)),ids=tuple(range(55)),space="a",
        fields=rng.normal(size=(11,5,2,156)),ramps=rng.normal(size=(11,5,2,6,20)),
        stages=[(SimpleNamespace(gate=SimpleNamespace(bank=f)),)])
    class Gate:
        def __init__(self,ref,space):
            assert ref is prior
            self.names=ref.names

        def verify(self,feature,fields,name,space):
            assert fields.shape==(2,276)
            return dict(margin=feature.sum()+fields.sum()+name)
    monkeypatch.setattr(replay.fast,"Prepared",Gate)
    p=np.arange(25)%6
    z=replay.earlier_scores(prior,current,p,"a")
    np.testing.assert_allclose(z,f[30:].sum((1,2))+p+
              current.fields[6:].reshape(25,-1).sum(1)+current.ramps[6:].reshape(25,-1).sum(1))
    with pytest.raises(ValueError):
        replay.earlier_scores(prior,current,np.full(25,6),"a")
    current.space="b"
    with pytest.raises(ValueError):
        replay.earlier_scores(prior,current,p,"a")


def test_empty_negative_group_uses_declared_pooled_prior_and_frontend_isolation():
    rng=np.random.default_rng(88)
    pos,neg=rng.normal(size=(2,50,10))
    w,meta=m.fit(pos,neg,np.ones(50,dtype=bool))
    assert meta[2]["count"]==0
    np.testing.assert_allclose(w[0][0],w[0][2])
    assert np.isfinite(w[1]).all()
    assert replay.frontend_space("x",SimpleNamespace(space="a"))!=replay.frontend_space("x",SimpleNamespace(space="b"))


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
    with pytest.raises(ValueError):
        b.register(iq[30:55],names[6:],ids[30:],space="s",proposals=np.full(25,6))
    assert len(b.names)==6
    with pytest.raises(ValueError):
        b.register(iq[30:55],names[6:],ids[30:],space="s",proposals=np.arange(25)%6)
    p=np.arange(25)%6
    prior=np.linspace(-2.,2.,25)
    expected=m.combine(prior,m.guard.scores(b.model[0],*m.measure(iq[30:55]))[np.arange(25),p,0])
    b.register(iq[30:55],names[6:],ids[30:],space="s",proposals=p,prior=prior)
    np.testing.assert_allclose(b.exposure,expected)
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_exposure_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
