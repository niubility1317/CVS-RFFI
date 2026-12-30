import numpy as np
import pytest
from experiments.osr import budget_nomination as m


def test_opposite_support_blocks_after_self_exclusion():
    codes=np.array([[j for j in range(4) if j!=b] for b in np.arange(40)%20//5])
    table=np.broadcast_to(codes[:,None,:,None],(40,6,3,2))
    for half in (0,1):
        ids=np.flatnonzero(np.arange(40)%20//10!=half)
        v=m.matched(table,ids,half)
        assert v.shape==(20,6,2,2)
        np.testing.assert_array_equal(v[:,0,:,0],np.tile(np.arange(2)+half*2,(20,1)))
        with pytest.raises(ValueError):
            m.matched(table,ids,1-half)


def test_registration_replay_and_causal_positive_negative_pairing():
    rng=np.random.default_rng(0)
    known=rng.normal(size=(120,6,15))
    history=[]
    _,old=m.train_policy(known,None,history,None)
    assert not history and len(old[1])==120
    registered=rng.normal(size=(160,8,15))
    arrivals=rng.normal(size=(40,6,15))
    params,current=m.train_policy(registered,arrivals,history,old)
    assert len(history)==1 and history[0][0] is old and (history[0][1][1]==2).all()
    assert len(current[1])==160
    p=registered[:,:,0].argmax(1)
    a=registered[:,:,1].argmax(1)
    left,right=rng.normal(size=(2,160))
    z=m.classify(params,registered,p,a,left,right)
    single=m.classify(params,registered[:1],p[:1],a[:1],left[:1],right[:1])
    np.testing.assert_allclose(z[:1],single,atol=1.e-10)
    np.testing.assert_array_equal(z[:,m.ARMS.index('field')],left)
    np.testing.assert_array_equal(z[:,m.ARMS.index('signature')],right)


def test_no_arriving_shot_in_old_reference():
    rng=np.random.default_rng(2)
    ids=np.arange(160)
    y=ids[-40:]
    g=rng.normal(size=(40,160,6))
    h=rng.normal(size=(40,160,4))
    raw=rng.normal(size=(40,6,3,2))
    closed=[(None,rng.normal(size=(20,6,2))) for _ in range(2)]
    first=m.cross(g,h,y,ids,raw,closed,1)
    g[:,120:]=h[:,120:]=1.e6
    dup=m.cross(g,h,y,ids,raw,closed,1)
    np.testing.assert_array_equal(first,dup)
    assert first.shape==(40,6,15)
