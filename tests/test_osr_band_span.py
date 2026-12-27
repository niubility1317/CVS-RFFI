import numpy as np
import pytest

from experiments.osr import band_span as s, cohort_offset as r67
from experiments.osr.score import methods


def test_projectors_invariant_and_positive():
    rng=np.random.default_rng(724)
    x=rng.normal(size=(11,2,256))
    rotated=np.stack((-x[:,1],x[:,0]),axis=1)
    a=s.spectrum(x)
    g,d=s.kernel(a,a)
    np.testing.assert_allclose(g,s.kernel(s.spectrum(3*rotated),a)[0],atol=1.e-7)
    np.testing.assert_allclose(g.diagonal(),d,atol=1.e-12)
    assert np.linalg.eigvalsh(g).min()>=-1.e-10
    with pytest.raises(ValueError):
        s.spectrum(x[:,:,:255])


def test_ridge_coverage_equals_explicit_whitened_feature_space():
    rng=np.random.default_rng(725)
    n,k,d=7,5,19
    x=rng.normal(size=(n*k,d))
    q=rng.normal(size=(11,d))
    gram=s.Span(x@x.T,k)
    z=gram(q@x.T,(q*q).sum(1))
    q=q-x.mean(0)
    x=x-x.mean(0)
    c=x.reshape(n,k,d).mean(1)
    residual=x-np.repeat(c,k,axis=0)
    scatter=residual.T@residual
    lam=np.trace(scatter)/(n*(k-1))
    metric=np.linalg.inv(np.eye(d)+scatter/lam)
    ridge=np.trace(residual@metric@residual.T)/(n*(k-1)*k)
    h=q@metric@c.T
    projection=h@np.linalg.inv(c@metric@c.T+ridge*np.eye(n))
    expected=(projection*h).sum(1)/((q@metric)*q).sum(1)
    np.testing.assert_allclose(z,expected,atol=1.e-11)
    assert np.all((z>0)&(z<1))


def test_entire_identity_excluded_and_query_order_irrelevant():
    rng=np.random.default_rng(727)
    x=rng.normal(size=(30,4,320))
    K=s.grams(x,x)[0]
    baseline=next(s.episodes(K))[1]
    x[1:5]=rng.normal(size=x[1:5].shape)
    moved=next(s.episodes(s.grams(x,x)[0]))[1]
    np.testing.assert_array_equal(baseline,moved)
    model=s.fit(K,5)
    a=s.project(model,*s.grams(x[:4],x))
    np.testing.assert_allclose(a[1:2],s.project(model,*s.grams(x[1:2],x)),atol=1e-11)
    with pytest.raises(ValueError):
        next(s.episodes(K[:,:29,:29]))


def test_registration_controls_and_reloading(tmp_path):
    rng=np.random.default_rng(728)
    x=rng.normal(size=(9,5,s.DEPTH,320)).astype('f')*.02
    for j,width in s.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    names=tuple('abcdefghi')
    ids=tuple(map(str,range(45)))
    params=dict(table=rng.normal(size=(4,139))*.01)
    state=control=None
    q=x[8]
    for start,n in [(0,6),(6,8)]:
        def reg(module,previous,dim):
            return module.Membership.register(names[start:n],ids[5*start:5*n],x[start:n,:,:dim],
                    previous=previous,params=None if start else params,space=module.SPACE)
        state=reg(s,state,s.DEPTH)
        control=reg(r67,control,s.branch.DEPTH)
        p=tmp_path/f'{n}.npz'
        state.save(p)
        state=s.Membership.load(p)
        v=state.scores(q,space=s.SPACE)[0]
        b=control.scores(q[:,:s.branch.DEPTH],space=r67.SPACE)[0]
        np.testing.assert_allclose(v[:,4],b[:,6],atol=1e-10)
        assert state.verify_one(q[0],space=s.SPACE)['margin']==pytest.approx(v[0,-1])
        with pytest.raises(ValueError):
            r67.Membership.load(p)
    assert methods(dict(verifier='device_predictive',predictive_model='band_span'))==(s.ARMS,s.PRIMARY)
