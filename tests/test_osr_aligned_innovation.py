import numpy as np
import pytest
from experiments.osr import innovation_verifier as m,aligned_innovation as runner
from experiments.osr.tangent import ideal


def synthetic(count):
    rng=np.random.default_rng(195)
    ts=np.arange(256)
    h=rng.normal(size=(count,4))+1j*rng.normal(size=(count,4))
    src=np.where(ts[None]<200,ideal(ts[None]-np.arange(4)[:,None],False),ideal(ts[None]-np.arange(4)[:,None],True))
    y=h@src+.08*(rng.normal(size=(count,256))+1j*rng.normal(size=(count,256)))
    return np.stack((y.real,y.imag),axis=1)


def test_signed_direction_and_complex_whitening():
    rng=np.random.default_rng(199)
    def c(*shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)
    r=c(3,7)
    d=c(3,8,7)
    A=c(7,7)
    P=A@A.conj().T
    out=m.projection(r,d,P)
    for a,b in zip(out,m.projection(r@A,d@A,np.eye(7)),strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-10)
    np.testing.assert_allclose(out[0],m.projection(r*2.,d*3.,P)[0],atol=1.e-10)
    np.testing.assert_allclose(-out[0],m.projection(r,-d,P)[0])
    same=m.projection(r,r[:,None]*1j,P)
    np.testing.assert_allclose(same[1],0.,atol=1.e-10)
    np.testing.assert_allclose(same[2],1.,atol=1.e-10)


def test_pooled_t_ratio():
    from scipy.stats import t
    rng=np.random.default_rng(199)
    positive=rng.normal(size=(30,8))
    neg=rng.normal(size=(25,8))-.4
    x=rng.normal(size=(4,6,8))
    a,b,v=m.calibration(positive,neg)
    ref=t.logpdf(x,4,loc=a,scale=np.sqrt(v/2.))-t.logpdf(x,4,loc=b,scale=np.sqrt(v/2.))
    np.testing.assert_allclose(m.likelihood(x,(a,b,v)),ref,atol=1.e-10)


def test_prefixes_and_original_gp_scores(tmp_path):
    rng=np.random.default_rng(199)
    iq=synthetic(82)
    names=tuple("abcdefghijklmnop")
    ids=tuple(range(80))
    bank=m.Bank()
    bank.register(iq[:30],names[:6],ids[:30],space="s")
    np.testing.assert_allclose(m.scores(bank.model,*m.measure(iq[-2:]))[:,:,0],0.,atol=1.e-8)
    last=[]
    for old,n in ((6,11),(11,16)):
        with pytest.raises(ValueError):
            bank.register(iq[5*old:5*n],names[old:n],ids[5*old:5*n],space="s",proposals=np.full(25,old,int))
        info=bank.register(iq[5*old:5*n],names[old:n],ids[5*old:5*n],space="s",proposals=rng.integers(old,size=25))
        assert info["history"][:-1]==last
        last=info["history"]
    root=tmp_path/"sixteen.npz"
    bank.save(root)
    loaded=m.Bank.load(root,names,ids,space="s")
    with pytest.raises(ValueError):
        m.Bank.load(root,names,ids,space="w")
    x,e=m.measure(iq[-2:])
    scores=m.scores(loaded.model,x,e)
    previous=m.gp.calibrate(bank.values,bank.errors)[0]
    np.testing.assert_allclose(scores[:,:,10],m.gp.scores(previous,x,e)[:,:,0],atol=1.e-9)
    base=rng.normal(size=(2,16,len(runner.CONTROL)))
    full=runner.fuse(base,scores)
    for j in (0,15):
        for k in m.METHODS:
            ans=bank.verify(iq[-1],names[j],base[1,j,runner.CONTROL.index("locked_clipped")],space="s",method=k)
            assert ans["margin"]==pytest.approx(full[1,j,runner.COLUMNS.index("locked_innov_"+k)],abs=1.e-8)
