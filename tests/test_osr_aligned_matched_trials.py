import numpy as np
import pytest
from experiments.osr import matched_trials_verifier as m,aligned_matched_trials as runner


def test_equal_weighted_choice_and_order():
    rng=np.random.default_rng(193)
    z=rng.normal(size=(20,6,2))
    y=rng.integers(6,size=20)
    values=m.scales([(z,y,1.)])
    for i in (0,1):
        assert values[i]==pytest.approx(m.cov.fit_scale([(z[:,:,i],y)],1.),abs=1.e-9)
    np.testing.assert_allclose(values,m.scales([(np.tile(z,(2,1,1)),np.tile(y,2),.5)]))


def test_all_foreign_shots_use_held_position(monkeypatch):
    x=np.empty((11,5,m.WIDTH))
    x[:]=np.arange(55).reshape(11,5,1)
    def gallery(z):
        assert z.shape[:2]==(6,4)
        return z[:,:,0],None
    def both(ref,q):
        assert not set(q[:,0]).intersection(ref.ravel())
        assert len(set(q[:,0]%5))==1
        return np.broadcast_to(q[:,0,None,None],(len(q),6,2))
    monkeypatch.setattr(m,"fit",gallery)
    monkeypatch.setattr(m,"both",both)
    pos,neg=m.folds(x[:6],x[6:])
    np.testing.assert_array_equal(pos[:,0,0],np.arange(30).reshape(6,5).T.ravel())
    np.testing.assert_array_equal(neg[:,0,0],np.arange(30,55))


def test_matched_load_and_previous_controls(tmp_path):
    rng=np.random.default_rng(193)
    iq=rng.normal(size=(55,*m.INPUT))
    names=tuple("abcdefghijk");ids=tuple(range(55))
    bank=m.Bank()
    bank.register(iq[:30],names[:6],ids[:30],space="s")
    q=rng.normal(size=(3,*m.INPUT))
    s=m.scores(bank.model,*m.measure(q))
    np.testing.assert_array_equal(s,np.zeros_like(s))
    test=rng.integers(6,size=25)
    info=bank.register(iq[30:],names[6:],ids[30:],space="s",proposals=test)
    trial=info["history"][0]
    assert trial["positive"]*trial["weight"]==trial["negative"]
    f=tmp_path/"state.npz"
    bank.save(f)
    with pytest.raises(ValueError):
        m.cov.Bank.load(f,names,ids,space="s")
    loaded=m.Bank.load(f,names,ids,space="s")
    scored=m.scores(loaded.model,*m.measure(q))
    prev=m.cov.calibrate(bank.values,bank.errors,test)[0]
    old=m.cov.scores(prev,*m.measure(q))
    np.testing.assert_allclose(scored[:,:,[3,10]],old[:,:,:2],atol=1.e-8)
    np.testing.assert_allclose(scored[:,:,0],scored[:,:,1]+scored[:,:,2]-scored[:,:,3],atol=1.e-9)
    for j in (0,8):
        v=loaded.verify(q[1],names[j],0.,space="s")
        assert v["margin"]==pytest.approx(np.tanh(.5*scored[1,j,0]),abs=1.e-9)
