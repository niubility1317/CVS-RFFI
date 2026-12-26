import numpy as np
import pytest
from experiments.osr.drift import (Drift,measure,source_fit,distribution,null_increase,normalized,
                                   logpdf,wrap)
from experiments.osr.preamble import Preamble
from experiments.osr.score import collisions
from experiments.osr.expansion import mixture


def test_estimation_and_rejection_of_held_receiver():
    rng = np.random.default_rng(7171)
    r,d,y,i = (u.flatten() for u in np.indices((4,3,6,24)))
    rx = np.array([1,3,4,6])[r]
    channel = rng.normal(size=(6,20))+1j*rng.normal(size=(6,20))
    omega = .05*(y-3)+.015*(d-1)
    v = np.tile(channel[y],(1,13))[:,:256]*np.exp(1j*omega[:,None]*np.arange(256)/20)
    clean = np.stack([v.real,v.imag],axis=1)
    noisy = clean+rng.normal(size=clean.shape)*.025
    estimate,quality = measure(clean)
    np.testing.assert_allclose(estimate,omega,atol=1e-12)
    assert np.median(measure(noisy)[1])>np.median(quality)
    params,diag = source_fit(noisy,rx,d+1,y)
    assert params[2]>.00005 and diag['common_day_rms_hz']>10*diag['centered_day_rms_hz']
    with pytest.raises(ValueError):
        source_fit(noisy,np.where(rx==1,8,rx),d+1,y)


def test_uncertainty_and_association():
    diff,v,_ = distribution(np.array([0.,.02]),np.array([0.,.01]),
                np.array([[np.pi-.01,-np.pi+.01]]),np.ones((1,2)),[1.,.01,.1,.1])
    assert abs(diff[0,0])==pytest.approx(np.pi)
    assert v[0,0]<v[1,0]
    rng=np.random.default_rng(24)
    base = rng.normal(size=(3,6))
    lp = np.tile(np.array([1.,-3.,.5])[:,None],(1,6))
    row = normalized((np.stack((base,base,base+lp,base,base+lp)),lp,lp,0))
    np.testing.assert_allclose(row[:,4],mixture(base))
    np.testing.assert_allclose(row[:,2],mixture(base))
    h = rng.normal(size=(18,6))
    ref = null_increase(h,4)
    h[np.arange(len(h)),np.arange(len(h))%6] = 1e5
    np.testing.assert_array_equal(ref,null_increase(h,4))


def test_control_and_replay(tmp_path):
    rng = np.random.default_rng(11)
    params=dict(mu=np.zeros(105),sd=np.ones(105),coeff=rng.normal(size=(6,12)))
    params['coeff'][3,:9]=0.
    params['coeff'][4,3:9]=0.
    for tag in ['exposed_','control_']:
        for i,m,n in [(0,105,10),(2,10,6),(4,6,1)]:
            params[f'{tag}w{i}']=.1*rng.normal(size=(n,m))
            params[f'{tag}b{i}']=np.zeros(n)
    x = rng.normal(size=(7,5,23,320))
    q = rng.normal(size=(10,23,320))
    ref = Preamble.register(x[4:],Preamble.register(x[:4],params=params))
    a = Drift.register(x[:4],params=dict(params,variance=np.array([1.,.005,.01,.01])))
    model = Drift.register(x[4:],a)
    s,ev = model.scores(q)
    np.testing.assert_allclose(ref.scores(q)[0][:,6],s[:,0],atol=1e-10)
    model.save(tmp_path/'state.npz')
    assert Drift.load(tmp_path/'state.npz').verify_one(q[2],6)['margin']==pytest.approx(s[2,6])
    assert (s[:,6]<=s[:,4]).all()
    with pytest.raises(ValueError):
        Drift.register(x[4:],a,params)
    np.savez(tmp_path/'pred.npz',ids=np.arange(10),evidence=ev)
    rows = collisions(tmp_path/'pred.npz',np.arange(10),'raw',7,np.arange(10),np.zeros(10,int),
                      s,[7],8,['m'+str(i) for i in range(8)])
    unknown = [r for r in rows if r['role']=='unknown' and r['neighbors']!='all']
    assert sum(r['mass'] for r in unknown)==pytest.approx(1)
    assert sum(r['mass']*r['m6_accept'] for r in unknown)==pytest.approx((s[7:,6]>=0).mean())
