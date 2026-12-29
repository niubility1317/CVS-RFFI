import numpy as np
import pytest
from experiments.osr import integral_verifier as m,aligned_integral as runner


def synthetic():
    rng=np.random.default_rng(188)
    def c(*shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)
    D=c(4,5,7,3)
    y=c(4,5,7)
    adj=D.conj().swapaxes(-1,-2)
    return D,y,adj@D,m.mv(adj,y)


def test_reml_gradient_and_restricted_density():
    from scipy.linalg import block_diag
    from scipy.optimize._numdiff import approx_derivative
    D,y,H,z=synthetic()
    par=np.array([-.53,.27])
    w,b=np.exp(par)
    F=np.vstack(D.reshape(-1,7,3))
    V=np.eye(len(F))+w*block_diag(*[a@a.conj().T for a in D.reshape(-1,7,3)])
    V=V+b*block_diag(*[a@a.conj().T for a in D.reshape(4,-1,3)])
    Y=y.ravel()
    P=np.linalg.inv(V)
    G=F.conj().T@P@F
    R=P-P@F@np.linalg.inv(G)@F.conj().T@P
    expected=(np.vdot(Y,R@Y-Y).real+np.linalg.slogdet(V)[1]+np.linalg.slogdet(G)[1]+.5*par@par)
    value,grad=m.reml(par,H,z)
    assert value==pytest.approx(expected,abs=1.e-8)
    num=approx_derivative(lambda a:m.reml(a,H,z)[0],par)
    np.testing.assert_allclose(grad,num.ravel(),atol=1.e-7)


def test_joint_likelihood_matches_dense_complex_observation_and_rotation():
    from scipy.linalg import block_diag
    D,y,H,z=synthetic()
    w,b=.37,1.31
    mu=np.array([.5+.3j,.6j,-.35])
    model=m.prepare(H[:3],z[:3],(w,b,mu))
    actual=m.likelihood(model,H[3],z[3])
    def density(A,v):
        B=np.vstack(A)
        C=np.eye(len(B))+b*B@B.conj().T+w*block_diag(*[a@a.conj().T for a in A])
        e=v.ravel()-B@mu
        return -np.linalg.slogdet(C)[1]-np.vdot(e,np.linalg.solve(C,e)).real
    for j in range(3):
        q,v=D[3,:1],y[3,:1]
        ref=density(np.vstack((D[j],q)),np.vstack((y[j],v)))-density(D[j],y[j])-density(q,v)
        assert actual[0,j]==pytest.approx(ref,abs=1.e-8)
    R=np.linalg.qr(D[0,0,:3])[0]
    p=R.conj().T@H@R
    r=m.mv(R.conj().T,z)
    alt=m.prepare(p[:3],r[:3],(w,b,R.conj().T@mu))
    np.testing.assert_allclose(actual,m.likelihood(alt,p[3],r[3]),atol=1.e-9)


def test_earlier_coefficient_controls_match():
    rng=np.random.default_rng(188)
    iq=rng.normal(size=(34,2,256))
    x,e=m.measure(iq)
    u,v=m.old.measure(iq)
    np.testing.assert_allclose(x[:,16:],u)
    np.testing.assert_allclose(e[:,128:],v)
    new,info=m.calibrate(x[:30].reshape(6,5,-1),e[:30].reshape(6,5,-1))
    prior=m.old.calibrate(u[:30].reshape(6,5,-1),v[:30].reshape(6,5,-1))[0]
    check=m.scores(new,x[30:],e[30:])
    ref=m.old.scores(prior,u[30:],v[30:])
    np.testing.assert_allclose(check[:,:,-4:],ref[:,:,[0,9,3,8]],atol=1.e-10)
    assert all(t["after"]<=t["before"] for t in info["models"])


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(188)
    iq=rng.normal(size=(57,2,256))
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_integral_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
