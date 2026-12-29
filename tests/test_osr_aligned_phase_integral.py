import numpy as np
import pytest
from experiments.osr import phase_integral_verifier as m,aligned_phase_integral as runner


def test_gram_and_discrete_gaussian_marginal():
    rng=np.random.default_rng(191)
    y,_=m.measure(rng.normal(size=(6,*m.INPUT)))
    c=m.correlations(y[:1],y[1:])
    for g in range(8):
        expected=np.sum(y[0].reshape(m.INPUT)*np.roll(y[1:].reshape(5,*m.INPUT),-g,axis=1),axis=(1,2))
        np.testing.assert_allclose(c[0,:,g],expected,atol=1.e-11)
    for k in (2,5,6):
        r=.27
        A=(1.-r)*np.eye(k)+r*np.ones((k,k))
        g=y[:k]@y[:k].T
        a,b=m.constants(79.,r,k)
        ref=-79./2.*(np.linalg.slogdet(A)[1]+np.trace((np.linalg.inv(A)-np.eye(k))@g))
        np.testing.assert_allclose(a+b*np.triu(g,1).sum(),ref)


def test_full_integration_against_independent_enumeration():
    rng=np.random.default_rng(191)
    z,_=m.measure(rng.normal(size=(6,*m.INPUT)))
    c=m.correlations(z,z)
    energy=m.support_energy(c[:5,:5])
    terms=m.joint_cpu(energy,c[5:,:5][None],3.1)[0,0]
    # Alternate gauge: fix first support, freely rotate remaining four and the probe.
    shifts=np.vstack((np.zeros(8**5,int),np.indices((8,)*5).reshape(5,-1)))
    sums=sum(c[i,j,(shifts[j]-shifts[i])%8] for i in range(6) for j in range(i+1,6))
    np.testing.assert_allclose(terms,[np.log(np.exp(3.1*sums).mean()),sums.max()],atol=1.e-12)


def test_enrollment_orbit_invariance_and_repeated_identity():
    rng=np.random.default_rng(191)
    raw=rng.normal(size=(4,*m.INPUT))
    iq=np.repeat(raw,5,axis=0)+.6*rng.normal(size=(20,*m.INPUT))
    rotated=np.stack([np.roll(z,rng.integers(8),axis=0) for z in iq])
    results=[]
    for v in (iq,rotated):
        x,e=m.measure(v)
        a,info=m.calibrate(x.reshape(4,5,-1),e.reshape(4,5,-1))
        assert info["rho"]>.2
        z=m.scores(a,*m.measure(raw))
        np.testing.assert_array_equal(z[:,:,0].argmax(1),np.arange(4))
        results.append(z)
    np.testing.assert_allclose(results[0][:,:,0],results[1][:,:,0],rtol=1.e-6)
    with pytest.raises(ValueError):
        m.measure(np.ones((2,*m.INPUT)))


def test_prefix_reload_and_one_at_a_time(tmp_path):
    rng=np.random.default_rng(191)
    iq=rng.normal(size=(57,*m.INPUT))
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
            assert u["margin"]==pytest.approx(matrix[-1,j,runner.COLUMNS.index("locked_haar_"+k)],abs=1.e-9)
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],names[0],0.,space="b")
    with pytest.raises(ValueError):
        loaded.verify(iq[-1],"unknown",0.,space="s")
