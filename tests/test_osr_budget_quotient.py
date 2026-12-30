from experiments.osr import budget_quotient as q
import numpy as np


def test_invariance_under_common_complex_response():
    rng=np.random.default_rng(7)
    h=rng.normal(size=(4,12))+1j*rng.normal(size=(4,12))
    a=rng.normal(size=h.shape)+1j*rng.normal(size=h.shape)
    b=rng.normal(size=h.shape)+1j*rng.normal(size=h.shape)
    assert np.allclose(q.project(a*h,b*h),q.project(a,b))
    assert not np.allclose(q.project(a*1j,b),q.project(a,b))


def test_joint_fit_preserves_frequency_and_respects_packet_isolation():
    rng=np.random.default_rng(3)
    t=np.arange(256)
    freq=np.linspace(-.25,.25,123)
    base=np.where(t<200,q.ideal(t,False),q.ideal(t,True))
    test=base*np.exp(1j*freq[:,None]*t/20.)
    noise=rng.normal(size=test.shape)+1j*rng.normal(size=test.shape)
    test+=noise*.03
    iq=np.stack([test.real,test.imag],axis=1)
    x=q.measure(iq[:120])
    assert np.abs(x[-1][:,0]-freq[:120]).mean()<.005
    y=q.measure(iq[120:])
    one=q.measure(iq[120:121])
    score=rng.normal(size=(120,6,3,2))
    params=q.learn(x,score)
    table=rng.normal(size=(3,6,4,2))
    z=q.estimated(y,x,table,params)
    assert z.shape==(3,6) and np.allclose(z[:1],q.estimated(one,x,table[:1],params))
