import numpy as np
import pytest
from scipy.optimize import nnls
from experiments.osr import budget_precision as m


def test_variance_competition():
    rng=np.random.default_rng(3)
    for _ in range(15):
        x=rng.normal(size=(12,2))
        y=rng.normal(size=12)
        np.testing.assert_allclose(m.nnls2(x.T@x,x.T@y),nnls(x,y)[0],atol=1.e-10)


def test_noise_constant_within_class_is_not_a_new_signal():
    rng=np.random.default_rng(1)
    z=rng.normal(size=(60,10))
    v=np.broadcast_to(np.eye(10),(60,10,10))
    params=m.Model.fit((z,v,2*v))
    # Numerical roundoff aside, a constant component is absorbed by the intercept.
    pred=params.predict((z[:7],v[:7],v[:7]*2))
    assert pred.shape==(7,4,4)
    np.testing.assert_allclose(pred[:,:,0],pred[:,:,3],atol=3.e-4)
    with pytest.raises(ValueError):
        m.Model.fit((z[:13],v[:13],v[:13]))


def test_per_probe_covariance_and_identity_permutation():
    rng=np.random.default_rng(77)
    z=rng.normal(size=(90,8))
    a=rng.normal(size=(90,8,3))
    v=a@a.transpose(0,2,1)
    data=(z,v,v*.4+np.eye(8))
    truth=m.Model.fit(data)
    score=truth.predict(m.metric.part(data,slice(0,5)))
    one=truth.predict(m.metric.part(data,slice(0,1)))
    np.testing.assert_allclose(one,score[:1],atol=1.e-6)
    order=[3,2,1,5,0,4]
    indices=np.arange(90).reshape(-1,15)[order].ravel()
    other=m.Model.fit(m.metric.part(data,indices))
    np.testing.assert_allclose(score[:,order],other.predict(m.metric.part(data,slice(0,5))),atol=1.e-5)
