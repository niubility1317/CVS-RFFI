import numpy as np
import pytest
from experiments.osr import matrix_gp_verifier as m,aligned_matrix_gp as runner
from experiments.osr.tangent import ideal


def synthetic(count):
    rng=np.random.default_rng(195)
    ts=np.arange(256)
    h=rng.normal(size=(count,4))+1j*rng.normal(size=(count,4))
    src=np.where(ts[None]<200,ideal(ts[None]-np.arange(4)[:,None],False),ideal(ts[None]-np.arange(4)[:,None],True))
    y=h@src+.08*(rng.normal(size=(count,256))+1j*rng.normal(size=(count,256)))
    return np.stack((y.real,y.imag),axis=1)


def test_joint_density_ratio_with_complex_covariance():
    rng=np.random.default_rng(198)
    d,n,k=7,12,2.6
    def c(*shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)
    y=c(n+1,d)
    A=c(n,n)
    K=A@A.conj().T+np.eye(n)
    P=np.linalg.inv(K)
    S=y[:-1].conj().T@P@y[:-1]
    cov=m.matrices(S,k,n)[0]
    def score(link):
        r=link[None]@K
        v=80.+(link@K@link.conj().T).real
        C=np.block([[K,r.conj().T],[r,np.array([[v]])]])
        scatter=y.conj().T@np.linalg.solve(C,y)
        value=-d*np.linalg.slogdet(C)[1]-(n+1+k+d)*np.linalg.slogdet(k*np.eye(d)+scatter)[1]
        return value,(y[-1]-link@y[:-1])
    u,eu=score(c(n)*.2)
    v,ev=score(c(n)*.2)
    calculated=m.predictive(eu[None],ev[None,None],np.array([80.]),np.array([[80.]]),np.linalg.inv(cov),n+k)
    np.testing.assert_allclose(calculated[0,0],(v-u)/d,atol=1.e-10)


def test_observation_utility_and_exact_reference():
    x,e=m.measure(synthetic(34))
    z=x[:30].reshape(6,5,-1)
    v=e[:30].reshape(6,5,-1)
    model,meta=m.calibrate(z,v)
    old=m.gp.calibrate(z,v)[0]
    assert meta["objective"]["estimated"]<=meta["objective"]["fixed"]+1.e-7
    out=m.scores(model,x[30:],e[30:])
    ref=m.gp.scores(old,x[30:],e[30:])
    np.testing.assert_allclose(out[:,:,1],ref[:,:,0],atol=1.e-9)
    np.testing.assert_allclose(out[:,:,-1]+out[:,:,-2],out[:,:,0],atol=1.e-10)


def test_each_packet_can_have_an_independent_initial_phase():
    rng=np.random.default_rng(198)
    iq=synthetic(34)
    a=(iq[:,0]+1j*iq[:,1])*np.exp(1j*rng.uniform(-np.pi,np.pi,size=(len(iq),1)))
    results=[]
    for signal in (iq,np.stack((a.real,a.imag),axis=1)):
        x,e=m.measure(signal)
        state,_=m.calibrate(x[:30].reshape(6,5,-1),e[:30].reshape(6,5,-1))
        results.append(m.scores(state,x[30:],e[30:]))
    np.testing.assert_allclose(*results,rtol=1.e-5,atol=1.e-6)


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(198)
    iq=synthetic(57)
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_matrixgp_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
