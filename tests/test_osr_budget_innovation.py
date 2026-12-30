import numpy as np
import pytest
from experiments.osr import budget_innovation as m


def signal(seed=13,count=6):
    rng=np.random.default_rng(seed)
    taps=rng.normal(size=(count,len(m.LAGS)))+1j*rng.normal(size=(count,len(m.LAGS)))
    x=np.zeros((count,256),complex)
    x[:,m.TIMES]=taps@m.DESIGN.T
    x+=.15*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
    return np.stack((x.real,x.imag),axis=1)


def test_projected_energy_matches_direct_profile():
    x=signal()
    f=m.field.measure(x)
    g,h,e=m.observe(x,f)
    b,op=m.projected_operators()
    np.testing.assert_allclose(m.Q.conj().T@b,0.,atol=1.e-12)
    np.testing.assert_allclose(m.D.T@m.D,np.eye(116),atol=1.e-12)
    y=x[:,0]+1j*x[:,1]
    y=y[:,m.TIMES]*np.exp(-1j*f[-1][:,:1]*m.TIMES/20.)/np.sqrt(np.mean(abs(y[:,20:180])**2,1,keepdims=True))
    taps=m.field.solve(m.DESIGN,y,e)
    residual=y-(y@m.Q.conj())@m.Q.T
    z=np.random.default_rng(2).normal(size=(1,116))*(1.+.4j)
    for j in range(len(x)):
        mat=np.einsum('l,ltd->td',taps[j],b)
        np.testing.assert_allclose((h[j]@op).reshape(116,116),mat.conj().T@mat,atol=1.e-11)
        np.testing.assert_allclose(g[j],mat.conj().T@residual[j],atol=1.e-11)
        resp=b@z[0]
        penalty=(resp.conj()@resp.T).reshape(1,-1)
        d=m.improvements((g[j:j+1],h[j:j+1],e[j:j+1]),(np.repeat(z,4,0),np.repeat(penalty,4,0)))
        direct=(np.linalg.norm(residual[j])**2-np.linalg.norm(residual[j]-mat@z[0])**2)/(e[j]+1.e-6)
        np.testing.assert_allclose(d,direct,rtol=1.e-10)


def test_global_gain_and_single_packet_invariance():
    x=signal(count=30)
    phase=np.array([[0.,-1.],[1.,0.]])
    obs=lambda u:m.observe(u,m.field.measure(u))
    a=obs(x)
    for original,other in zip(a,obs(3*(phase@x[:1])),strict=True):
        np.testing.assert_allclose(original[:1],other,rtol=1.e-7,atol=1.e-10)
    with pytest.raises(ValueError):
        m.templates(a,3)
    model=m.templates(a,2)
    assert np.isfinite(m.improvements(a,model)).all()


def test_control_and_sign_symmetry():
    x=np.random.default_rng(4).normal(size=(8,4,6))
    old=np.linspace(-1.,1.,8)
    np.testing.assert_allclose(m.decisions(-x,-old),-m.decisions(x,old))
    assert np.array_equal(m.decisions(x,old)[:,m.ARMS.index('field')],old)
