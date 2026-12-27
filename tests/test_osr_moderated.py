import numpy as np
import pytest
from scipy.special import logsumexp

from experiments.osr import device_predictive as old, moderated as m
from experiments.osr.score import methods


def fixture():
    rng=np.random.default_rng(712)
    x=rng.normal(size=(6,5,32,320))*np.linspace(.1,1.5,6)[:,None,None,None]
    x+=rng.normal(size=(6,1,32,320))
    for j,d in enumerate(old.D.astype(int)):
        x[:,:,j,d:]=0.
    return x


def test_sampling_noise_matches_full_covariance_and_masked_control():
    x=fixture()
    center,w,noise=m.moments(x)
    v=np.cov(x[3,:,0,:64],rowvar=False)
    assert w[3,0]==pytest.approx(np.trace(v))
    assert noise[3,0]==pytest.approx(8/18*(np.trace(v@v)-np.trace(v)**2/4))
    local,alpha=m.moderate(w,noise)
    assert ((alpha>=0)&(alpha<=1)).all()
    np.testing.assert_allclose(local.mean(0),w.mean(0))
    known=m.Gallery(5,center,w,noise)
    z=known(x[:,0])
    np.testing.assert_allclose(z[:,0,:-1],old.Gallery(x)(x[:,0]),atol=1.e-10)
    np.testing.assert_allclose(m.calibration(x)[:,0,:-1],old.calibration(x)[1],rtol=1.e-9,atol=1.e-9)
    with pytest.raises(ValueError):
        m.moments(x[:,:2])


def test_heterogeneous_predictive_matches_explicit_density():
    x=fixture()
    c,w,noise=m.moments(x)
    g=m.Gallery(5,c,w,noise)
    z=g(x[:,0])
    j,d=4,int(old.D[4])
    tr=m.moderate(w,noise)[0][:,j]/d
    b=max(0.,np.var(c[:,j,:d],axis=0,ddof=1).mean()-w[:,j].mean()/(5*d))
    bg=b+w[:,j].mean()/d
    var=tr+tr*b/(tr+5*b)
    mu=c[:,j,:d].mean(0)
    mean=mu+5*b/(5*b+tr[:,None])*(c[:,j,:d]-mu)
    q=x[:,0,j,:d]
    loglike=-.5*(np.log(var)*d+np.square(q[:,None]-mean).sum(2)/var)
    base=-.5*(np.log(bg)*d+np.square(q-mu).sum(1)/bg)
    np.testing.assert_allclose(z[:,1,j],(logsumexp(loglike,axis=1)-np.log(len(x))-base)/d,atol=1.e-10)
    np.testing.assert_allclose(g(x[:1,0]),z[:1],atol=1.e-12)


def test_shared_identity_penalizes_switching_and_held_tx_is_excluded():
    ratio=np.zeros((2,4,32))
    ratio[0,0]=ratio[1,0]=.5
    ratio[1,:2,:16]=ratio[1,1::-1,:16].copy()
    a,b=m.pool(ratio)
    np.testing.assert_array_equal(a[:-1],b[:-1])
    assert a[-1]>b[-1]
    x=fixture()
    before=next(m.episodes(x))[1]
    x[0,1:]*=20.
    np.testing.assert_array_equal(before,next(m.episodes(x))[1])
    assert methods(dict(verifier='device_predictive',predictive_model='moderated'))==(m.ARMS,m.PRIMARY)
    with pytest.raises(ValueError):
        old.resolve(dict(predictive_model='typo'))
