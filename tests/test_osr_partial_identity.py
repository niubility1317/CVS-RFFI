import numpy as np
import pytest

from experiments.osr import partial_identity as m, band_span,cohort_offset
from experiments.osr.score import methods


def test_conditioning_on_rivals_agrees_with_explicit_removal():
    rng=np.random.default_rng(761)
    x=rng.normal(size=(25,12))
    q=rng.normal(size=(7,12))
    k=band_span.Span(x@x.T,5)
    cross,diagonal=q@x.T,np.square(q).sum(1)
    u,total=k.coordinates(cross,diagonal)
    observed=m.partial(k,cross,diagonal)
    expected=[]
    for j in range(5):
        others=np.arange(5)!=j
        a=k.normal[np.ix_(others,others)]
        b=k.normal[others,j]
        z=u[:,others]
        proj=np.linalg.solve(a,b)
        num=u[:,j]-z@proj
        varq=total-(np.linalg.solve(a,z.T).T*z).sum(1)
        vart=k.normal[j,j]-b@proj
        expected.append(num/np.sqrt(varq*vart))
    np.testing.assert_allclose(observed,np.stack(expected,axis=1),atol=1.e-11)
    assert np.min(observed)<0<np.max(observed)<=1.


def test_held_identity_cannot_shift_other_probes_or_metric():
    rng=np.random.default_rng(762)
    x=rng.normal(size=(25,m.DEPTH,320)).astype('f')*.03
    a=next(m.episodes(m.grams(x,x)[0]))[1]
    x[1:5]=rng.normal(size=x[1:5].shape)
    b=next(m.episodes(m.grams(x,x)[0]))[1]
    np.testing.assert_allclose(a,b,atol=1.e-12)
    assert np.all(a[:,2]<=a[:,1]+1.e-13)
    with pytest.raises(ValueError):
        next(m.episodes(np.ones((2,24,24))))
    same=np.array([[[.1,.9,-.2],[.1,.8,-.2]],[[.1,.9,-.2],[.8,.1,-.2]]])
    peaks=m.peaks(same)
    assert peaks[0,2]==pytest.approx(peaks[0,1]) and peaks[1,2]<peaks[1,1]


def test_trace_keeps_original_frozen_margin_and_query_isolation(tmp_path):
    rng=np.random.default_rng(763)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=old=None
    q=x[8]
    for start,n in [(0,6),(6,8)]:
        def enroll(module,prev,d):
            return module.Membership.register(list(map(str,range(start,n))),
                list(map(str,range(5*start,5*n))),x[start:n,:,:d],prev,
                params if not start else None,space=module.SPACE)
        model=enroll(m,model,m.DEPTH)
        old=enroll(cohort_offset,old,band_span.branch.DEPTH)
        p=tmp_path/f'{n}.npz'
        model.save(p)
        model=m.Membership.load(p)
        s,_,_,z=model.gate.full(q)
        a=old.scores(q[:,:band_span.branch.DEPTH],space=cohort_offset.SPACE)[0]
        np.testing.assert_allclose(s[:,4],a[:,6],atol=1e-10)
        assert z.shape==(len(q),2,n)
        np.testing.assert_allclose(s[[2]],model.scores(q[[2]],space=m.SPACE)[0],atol=1.e-10)
        assert model.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(s[0,-1])
        with pytest.raises(ValueError):
            band_span.Membership.load(p)
    assert methods(dict(verifier='device_predictive',predictive_model='partial_identity'))==(m.ARMS,m.PRIMARY)
