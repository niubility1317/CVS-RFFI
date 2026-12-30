import numpy as np
import pytest
from scipy.stats import multivariate_normal
from experiments.osr import budget_metric as m


def test_complex_noise_and_adjoint_covariance():
    x=np.zeros((2,2,256))
    x[:,0]=1.
    grad=np.random.default_rng(3).normal(size=(2,8,2,256))
    z=np.ones((2,8))
    _,noise,channel=m.moments(x,z,grad,np.array([2.,1.]))
    g=grad[0].reshape(8,512)
    np.testing.assert_allclose(noise[0],g@g.T,rtol=1.e-5)
    assert np.min(np.linalg.eigvalsh(channel))>-.001
    mats=m.directions()
    np.testing.assert_allclose(mats[0]@mats[0].T,np.eye(m.DIM//4),atol=1.e-6)


def test_log_determinant_and_identity_distribution():
    rng=np.random.default_rng(6)
    x=rng.normal(size=(60,8))
    v=np.broadcast_to(np.eye(8),(60,8,8))
    model=m.Model.fit((x,v,v))
    obs=(x[:3],v[:3],v[:3])
    score=model.predict(obs)
    ref=multivariate_normal(model.mean,model.within+model.between)
    usr=multivariate_normal(model.centers[1],model.within+model.posterior)
    np.testing.assert_allclose(score[:,1,0],usr.logpdf(x[:3])-ref.logpdf(x[:3]),atol=1.e-7)
    np.testing.assert_allclose(score[:1],model.predict(m.part(obs,slice(0,1))),atol=1.e-7)
    with pytest.raises(ValueError):
        m.Model.fit((x[:-1],v[:-1],v[:-1]))


def test_reliability_is_neutral_when_zero():
    rng=np.random.default_rng(4)
    old,anchor,base=rng.normal(size=(3,5))
    z=m.action(0.,rng.uniform(size=(5,6)),old,anchor,base)
    np.testing.assert_array_equal(z[:,0],old)
    np.testing.assert_array_equal(z[:,-1],anchor)


def test_rebuilt_omitted_covariance_and_prediction_shapes():
    rng=np.random.default_rng(16)
    x=rng.normal(size=(120,2,256))
    e=np.tile(np.eye(8),[120,1,1])
    sig=(rng.normal(size=(120,8)),e,e)
    g=m.field.measure(x)
    b,w,alpha,_=m.learn(sig,g,rng.normal(size=(120,6,3,2)))
    p=m.estimate(b,w,m.part(sig,slice(0,3)),m.part(g,slice(0,3)),g,rng.normal(size=(3,6,4,2)))
    assert p.shape==(3,6) and np.isfinite(p).all() and 0.<=alpha<=1.
