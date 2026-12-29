import numpy as np
import pytest
from scipy.special import softmax
from experiments.osr import tilt_verifier as m,aligned_tilt as runner


def test_selected_names_are_not_random_and_translation_cancels():
    rng=np.random.default_rng(185)
    z=rng.normal(size=(50,6))
    picks=np.argmax(z,axis=1)
    a=m.fit_scale([(z,picks)],0.)
    assert a>0 and m.fit_scale([],0.)==0.
    d=rng.normal(size=(50,1))
    assert m.fit_scale([(z+d,picks)],0.)==pytest.approx(a)
    ratio=m.centered(z,a)-m.centered(z,.6)
    np.testing.assert_allclose(np.exp(ratio),softmax(z*a,axis=1)/softmax(z*.6,axis=1))
    np.testing.assert_allclose(np.sum(softmax(z*.6,axis=1)*np.exp(ratio),axis=1),1.)


def test_equal_selection_tilts_annul_conditional_credit():
    rng=np.random.default_rng(185)
    x=rng.normal(size=(11,5))
    e=rng.exponential(size=(11,5))
    model=m.gallery(x,e)
    q=rng.normal(size=(5,2))
    err=np.ones((5,2,2))
    s=m.scores((model,.5,.5),q,err)
    np.testing.assert_allclose(s[:,:,0],0.,atol=1.e-14)
    np.testing.assert_allclose(s[:,:,1],s[:,:,m.METHODS.index("unselected")])
    s=m.scores((model,1.,0.),q,err)
    np.testing.assert_allclose(s[:,:,1],s[:,:,m.METHODS.index("absolute")],atol=1.e-13)
    np.testing.assert_allclose(s[:1],m.scores((model,1.,0.),q[:1],err[:1]),atol=1.e-13)


def test_incoming_replay_only_earlier_names_and_no_future_leak(tmp_path):
    rng=np.random.default_rng(185)
    iq=rng.normal(size=(131,2,256))
    ids=tuple(range(130))
    tx=tuple("abcdefghijklmnopqrstuvwxyz")
    b=m.Bank()
    with pytest.raises(ValueError):
        b.register(iq[:30],tx[:6],ids[:30],space="s",proposals=np.zeros(30,int))
    b.register(iq[:30],tx[:6],ids[:30],space="s")
    assert b.model[-1]==0.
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
        assert rec["selected"]==pytest.approx(b.model[-1])
    base=rng.normal(size=(1,26,len(runner.CONTROL)))
    all_scores=runner.fuse(base,m.scores(b.model,*m.measure(iq[-1:])))
    for j in [0,25]:
        for k in m.METHODS:
            margin=base[0,j,runner.CONTROL.index('locked_clipped')]
            u=b.verify(iq[-1],tx[j],margin,space="s",method=k)
            assert u["margin"]==pytest.approx(all_scores[0,j,runner.COLUMNS.index("locked_tilt_"+k)])
    with pytest.raises(ValueError):
        b.verify(iq[-1],tx[0],0.,space="q")
