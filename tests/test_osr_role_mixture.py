import numpy as np
import pytest
from scipy.special import logsumexp,softmax

from experiments.osr import band_span,band_growth,role_mixture as m,growth_sign
from experiments.osr.score import methods


def test_two_excluded_devices_contribute_only_their_probes():
    rng=np.random.default_rng(751)
    x=rng.normal(size=(8*5,35))
    i,j,a=next(m.episodes(x@x.T,5))
    assert (i,j)==(0,5)
    x[1:5]*=100.
    x[26:30]-=10.
    b=next(m.episodes(x@x.T,5))[2]
    np.testing.assert_array_equal(a,b)
    x[25]+=2.
    c=next(m.episodes(x@x.T,5))[2]
    np.testing.assert_array_equal(b[np.arange(8)!=5],c[np.arange(8)!=5])
    assert not np.array_equal(c[5],b[5])
    with pytest.raises(ValueError):
        next(m.episodes(x@x.T,7))


def test_likelihood_ratio_equals_direct_mixture_and_extreme_weights():
    rng=np.random.default_rng(752)
    h=rng.normal(size=(17,11))
    z=rng.normal(size=(17,3))
    C=np.array([[.6,.35],[.35,.4]])
    mu=np.array([[2.,1.],[1.,1.],[0.,-.5]])
    a=(mu[:2]-mu[2])@np.linalg.inv(C)
    rule=np.column_stack((a,-.5*np.sum((mu[:2]+mu[2])*a,axis=1)))
    v=m.ratios(h,z,6,rule)
    features=np.column_stack(((z[:,0]-5*z[:,1])/6,z[:,2]))
    r=features[:,None,:]-mu
    density=-.5*np.sum((r@np.linalg.inv(C))*r,axis=2)
    p=softmax(h,axis=1)[:,6:].sum(1)
    for col,first in enumerate((2,0)):
        expected=logsumexp(density[:,[first,1]],axis=1,b=np.column_stack((1-p,p)))-density[:,2]
        np.testing.assert_allclose(expected,v[:,col],atol=1.e-11)
    h[:,6:]-=1.e4
    np.testing.assert_allclose(m.ratios(h,z,6,rule)[:,0],0.,atol=1e-10)
    np.testing.assert_allclose(m.ratios(h,z,6,rule)[:,1],density[:,0]-density[:,2],atol=1e-10)
    np.testing.assert_allclose(m.ratios(h+700.,z,6,rule),m.ratios(h,z,6,rule),atol=1e-10)


def test_dynamic_role_model_reloads_and_matches_blind_replay(tmp_path):
    rng=np.random.default_rng(753)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    ours=old=None
    q=x[8]
    cfg=dict(branch_ref='r73',splits=['s6','s8'])
    folder=tmp_path/'r73/osr'
    folder.mkdir(parents=True)
    ids=np.arange(len(q))
    for start,n in [(0,6),(6,8)]:
        def register(method,prev):
            return method.Membership.register(list(map(str,range(start,n))),
                list(map(str,range(5*start,5*n))),x[start:n],prev,params if not start else None,space=m.SPACE)
        ours=register(m,ours)
        old=register(growth_sign,old)
        control,h,w,z=old.gate.full(q)
        np.savez(folder/f'pred-{n}.npz',names=ours.names,ids=ids,space=m.SPACE,
                 arms=band_growth.ARMS,split=f's{n}',evidence=h,witness=w,predictive=z)
        path=tmp_path/f'{n}.npz'
        ours.save(path)
        ours=m.Membership.load(path)
        s=ours.scores(q,space=m.SPACE)[0]
        np.testing.assert_allclose(s[:,5],control[:,7],atol=1.e-10)
        np.testing.assert_allclose(s,m.cached_replay(tmp_path/'r75',cfg,ours,ids)[0],atol=1e-10)
        assert ours.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(s[0,-1])
        with pytest.raises(ValueError):
            m.cached_replay(tmp_path/'r75',cfg,ours,ids[::-1])
        with pytest.raises(ValueError):
            growth_sign.Membership.load(path)
    assert methods(dict(verifier='device_predictive',predictive_model='role_mixture'))==(m.ARMS,m.PRIMARY)
