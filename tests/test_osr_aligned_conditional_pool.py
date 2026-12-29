import numpy as np
import pytest
from scipy.special import softmax
from experiments.osr import conditional_pool_verifier as m,aligned_conditional_pool as runner


def test_identity_and_selection_factors():
    rng=np.random.default_rng(189)
    x=rng.normal(size=(12,6,10))
    y=x[:,:,2].argmax(1)
    a=m.learn([(x,y)],"selected")
    assert a[2]>0 and a[0]==0
    p=m.log_choice(x,"selected",a)
    w=softmax(x[:,:,0],axis=1)
    np.testing.assert_allclose(np.exp(p).mean(1),1.)
    np.testing.assert_allclose((np.exp(p-m.centered(x[:,:,0]))*w).sum(1),1.)
    order=rng.permutation(6)
    b=m.learn([(x[:,order],np.argsort(order)[y])],"selected")
    np.testing.assert_allclose(a,b,atol=1.e-8)


def test_crossfit_leaves_out_the_same_position_everywhere():
    rng=np.random.default_rng(189)
    x,e=m.measure(rng.normal(size=(30,2,256)))
    x,e=x.reshape(6,5,-1),e.reshape(6,5,-1)
    original,y=m.crossfit(x,e)
    other=x.copy()
    other[1:,2]+=4.
    changed,_=m.crossfit(other,e)
    np.testing.assert_allclose(original[12],changed[12],atol=1.e-9)
    assert y[12]==0


def test_incoming_replay_only_earlier_names_and_no_future_leak(tmp_path):
    rng=np.random.default_rng(189)
    iq=rng.normal(size=(131,2,256))
    ids=tuple(range(130))
    tx=tuple("abcdefghijklmnopqrstuvwxyz")
    b=m.Bank()
    with pytest.raises(ValueError):
        b.register(iq[:30],tx[:6],ids[:30],space="s",proposals=np.zeros(30,int))
    b.register(iq[:30],tx[:6],ids[:30],space="s")
    np.testing.assert_allclose(m.scores(b.model,*m.measure(iq[-1:]))[:,:,0],0.,atol=1.e-12)
    for p in [None,np.zeros(24,int),np.zeros(25,float),np.full(25,6),np.full(25,-1)]:
        with pytest.raises(ValueError):
            b.register(iq[30:55],tx[6:11],ids[30:55],space="s",proposals=p)
        assert len(b.names)==6
    h=[]
    for old,n in [(6,11),(11,16),(16,26)]:
        rec=b.register(iq[5*old:5*n],tx[old:n],ids[5*old:5*n],space="s",
                        proposals=rng.integers(old,size=(n-old)*5))
        assert rec["history"][:-1]==h
        h=rec["history"]
        f=tmp_path/f"{n}.npz"
        b.save(f)
        with pytest.raises(ValueError):
            m.Bank.load(f,tx[:n],ids[:5*n][::-1],space="s")
        b=m.Bank.load(f,tx[:n],ids[:5*n],space="s")
        np.testing.assert_allclose(rec["selected"]["selected"],b.model[1]["selected"][1])
    base=rng.normal(size=(1,26,len(runner.CONTROL)))
    all_scores=runner.fuse(base,m.scores(b.model,*m.measure(iq[-1:])))
    for j in [0,25]:
        for k in m.METHODS:
            margin=base[0,j,runner.CONTROL.index('locked_clipped')]
            u=b.verify(iq[-1],tx[j],margin,space="s",method=k)
            assert u["margin"]==pytest.approx(all_scores[0,j,runner.COLUMNS.index("locked_pool_"+k)])
    with pytest.raises(ValueError):
        b.verify(iq[-1],tx[0],0.,space="q")
