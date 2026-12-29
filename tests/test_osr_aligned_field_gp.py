import numpy as np
import pytest
from experiments.osr import field_gp_verifier as m,aligned_field_gp as runner
from experiments.osr.tangent import ideal


def synthetic(count):
    rng=np.random.default_rng(195)
    ts=np.arange(256)
    h=rng.normal(size=(count,4))+1j*rng.normal(size=(count,4))
    src=np.where(ts[None]<200,ideal(ts[None]-np.arange(4)[:,None],False),ideal(ts[None]-np.arange(4)[:,None],True))
    y=h@src+.08*(rng.normal(size=(count,256))+1j*rng.normal(size=(count,256)))
    return np.stack((y.real,y.imag),axis=1)


def test_derivative_and_hermitian_kernel():
    from scipy.optimize._numdiff import approx_derivative
    iq=synthetic(20)
    x,e=m.measure(iq)
    h,y=m.observed(x)
    parts=m.components(h,e,5)
    S=y@y.conj().T/y.shape[1]
    assert np.linalg.eigvalsh(parts).min()>-1.e-10
    z=np.array([-.32,.19,-.3,.91,-1.])
    _,grad=m.objective(z,parts,S)
    reference=approx_derivative(lambda a:m.objective(a,parts,S)[0],z)
    np.testing.assert_allclose(grad,reference.ravel(),atol=1.e-7)


def test_block_posterior_matches_dense_conditioning():
    x,e=m.measure(synthetic(36))
    h,y=m.observed(x)
    parts=m.components(h[:30],e[:30],5)
    head,info=m.fit(parts,y[:30],m.SETTINGS["mixture"],5)
    coef,P,W,_=head
    K=m.kernel(h[30:],h[:30])
    values,_,_,_,sq,_,var=m.conditional(head,K,y[30:],e[30:])
    a,b,c,d,f=coef
    dense=np.linalg.inv(np.einsum("k,kij->ij",coef,parts))
    for j in range(6):
        k=a*K[0]+(b*K[0]+c*K[1])*(np.arange(30)//5==j)
        ref=(a+b+c)*K[2]+d+f*e[30:,0]-(k@dense@k.conj().T).diagonal().real
        np.testing.assert_allclose(var[:,j],ref,rtol=1.e-7,atol=1.e-9)
        np.testing.assert_allclose(sq[:,j],(abs(y[30:]-k@dense@y[:30])**2).mean(1),rtol=1.e-7)
    assert info["after"]<=info["before"] and np.isfinite(values).all()


def test_each_packet_can_have_an_independent_initial_phase():
    rng=np.random.default_rng(197)
    iq=synthetic(34)
    a=(iq[:,0]+1j*iq[:,1])*np.exp(1j*rng.uniform(-np.pi,np.pi,size=(len(iq),1)))
    results=[]
    for signal in (iq,np.stack((a.real,a.imag),axis=1)):
        x,e=m.measure(signal)
        state,_=m.calibrate(x[:30].reshape(6,5,-1),e[:30].reshape(6,5,-1))
        results.append(m.scores(state,x[30:],e[30:]))
    np.testing.assert_allclose(*results,rtol=1.e-5,atol=1.e-6)


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(197)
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_fieldgp_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
