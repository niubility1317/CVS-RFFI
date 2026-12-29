import numpy as np
import pytest
from experiments.osr import orbit_covariance_verifier as m,aligned_orbit_covariance as runner


def test_rotation_whitening_agrees_with_dense_small_subspace():
    rng=np.random.default_rng(192)
    z=np.zeros((12,8,976))
    z[:,:,:4]=rng.normal(size=(12,8,4))
    x,_=m.measure(z)
    W,g=m.whitening(x[:10])
    v=x.reshape(12,8,976)[:,:,:4]
    A=np.vstack([np.roll(v[:10],k,axis=1).reshape(10,-1) for k in range(8)])
    C=A.T@A/len(A)
    assert g==pytest.approx(np.trace(C@C)/np.trace(C))
    p,U=np.linalg.eigh(C)
    white=(U/np.sqrt(1.+p/g))@U.T
    ref=v[10:].reshape(2,-1)@white
    norm=ref/np.linalg.norm(ref,axis=1,keepdims=True)
    out=m.transform(x[10:],W).reshape(2,8,976)
    np.testing.assert_allclose(out[:,:,:4].reshape(2,-1),norm,atol=1.e-10)
    shifted=m.measure(np.roll(z[10:],3,axis=1))[0]
    np.testing.assert_allclose(np.roll(out,3,axis=1).reshape(2,-1),m.transform(shifted,W),atol=1.e-10)


def test_four_shot_likelihood_against_direct_enumeration():
    rng=np.random.default_rng(192)
    z=rng.normal(size=(3,8,976))
    x,_=m.measure(np.repeat(z,4,axis=0)+.35*rng.normal(size=(12,8,976)))
    q,_=m.measure(z[:1])
    h=m.field(x,4)[0]
    d,r=h[2:4]
    assert r>0
    dot=m.m.correlations(np.vstack((x[:4],q)),np.vstack((x[:4],q)))
    shifts=m.m.RELATIVE
    def eval_m(k):
        score=sum(dot[i,j,(shifts[j]-shifts[i])%8] for i in range(k) for j in range(i+1,k))
        a,b=m.m.constants(d,r,k)
        return a+m.m.partition(b*score)
    assert m.integrate(h,q)[0,0]==pytest.approx(eval_m(5)-eval_m(4),abs=1.e-8)


def test_registration_history_and_reload(tmp_path):
    rng=np.random.default_rng(192)
    X=rng.normal(size=(11,8,976))
    iq=np.repeat(X,5,axis=0)+rng.normal(size=(55,8,976))
    tx=tuple("abcdefghijk")
    ids=tuple(range(55))
    b=m.Bank()
    rec=b.register(iq[:30],tx[:6],ids[:30],space="s")
    assert rec['true']==rec['foreign']
    np.testing.assert_allclose(m.scores(b.model,*m.measure(X[:1]))[:,:,0],0.,atol=1.e-10)
    for bad in (None,np.zeros(23,int),np.full(25,6)):
        with pytest.raises(ValueError):
            b.register(iq[30:],tx[6:],ids[30:],space="s",proposals=bad)
    b.register(iq[30:],tx[6:],ids[30:],space="s",proposals=rng.integers(6,size=25))
    f=tmp_path/"state.npz"
    b.save(f)
    with pytest.raises(ValueError):
        m.Bank.load(f,tx,ids[::-1],space="s")
    read=m.Bank.load(f,tx,ids,space="s")
    v=m.scores(b.model,*m.measure(X[:2]))
    base=rng.normal(size=(2,11,len(runner.CONTROL)))
    full=runner.fuse(base,v)
    for j in (0,10):
        z=read.verify(X[0],tx[j],base[0,j,runner.CONTROL.index("locked_clipped")],space="s")
        assert z["margin"]==pytest.approx(full[0,j,runner.COLUMNS.index("locked_orbitcov_selected")],abs=1.e-8)
    with pytest.raises(ValueError):
        read.verify(X[0],"a",0.,space="b")
