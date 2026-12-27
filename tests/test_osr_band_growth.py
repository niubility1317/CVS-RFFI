import numpy as np
import pytest

from experiments.osr import band_growth as m, band_span as base
from experiments.osr.score import methods


def test_common_geometry_gain_equals_conditional_schur_complement():
    rng=np.random.default_rng(732)
    k,old,n=5,6,11
    x=rng.normal(size=(n*k,21))
    q=rng.normal(size=(7,21))
    G=m.Growth(x@x.T,k,old)
    c=q@x.T
    d=np.square(q).sum(1)
    result=G(c,d)
    x0=x[:old*k].mean(0)
    means=x.reshape(n,k,-1).mean(1)-x0
    residue=x-x0-np.repeat(means,k,axis=0)
    scatter=residue.T@residue
    lam=scatter.trace()/(n*(k-1))
    P=np.linalg.inv(np.eye(x.shape[1])+scatter/lam)
    ridge=(residue@P@residue.T).trace()/(n*(k-1)*k)
    kernel=means@P@means.T+np.eye(n)*ridge
    v=(q-x0)@P@means.T
    norm=np.sum(((q-x0)@P)*(q-x0),axis=1)
    inv=np.linalg.inv(kernel[:old,:old])
    cross=kernel[:old,old:]
    cond=kernel[old:,old:]-cross.T@inv@cross
    r=v[:,old:]-v[:,:old]@inv@cross
    predicted=((r@np.linalg.inv(cond))*r).sum(1)
    remaining=norm-((v[:,:old]@inv)*v[:,:old]).sum(1)
    np.testing.assert_allclose(result[:,2],predicted/remaining/(n-old),atol=1e-11)
    np.testing.assert_allclose(result[:,0],base.Span(x@x.T,k)(c,d))
    np.testing.assert_allclose(result[1:2],G(c[1:2],d[1:2]),atol=1e-12)


def test_leave_new_device_out_before_both_metric_and_projection():
    rng=np.random.default_rng(734)
    x=rng.normal(size=(55,40))
    a=next(m.episodes(x@x.T,6))[1]
    x[31:35]*=4.
    b=next(m.episodes(x@x.T,6))[1]
    np.testing.assert_array_equal(a,b)
    with pytest.raises(ValueError):
        next(m.episodes(x@x.T,10))


def test_registration_first_stage_and_dynamic_identity_independence(tmp_path):
    rng=np.random.default_rng(735)
    x=rng.normal(size=(11,5,m.DEPTH,320)).astype('f')*.02
    for j,width in base.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=None
    q=x[10]
    for a,b in [(0,6),(6,8),(8,10)]:
        model=m.Membership.register(list(map(str,range(a,b))),list(map(str,range(5*a,5*b))),
                x[a:b],model,params if not a else None,space=m.SPACE)
        p=tmp_path/f'{b}.npz'
        model.save(p)
        model=m.Membership.load(p)
        s=model.scores(q,space=m.SPACE)[0]
        if not a:
            np.testing.assert_array_equal(s[:,4:],np.repeat(s[:,4:5],4,axis=1))
        else:
            assert np.isfinite(s).all() and np.max(abs(s[:,4:5]-s[:,5:]))<=1
        single=model.verify_one(q[0],space=m.SPACE)
        assert single['margin']==pytest.approx(s[0,-1])
        for name in model.names:
            assert model.attach(single,name)['accepted']==single['accepted']
        with pytest.raises(ValueError):
            base.Membership.load(p)
    assert methods(dict(verifier='device_predictive',predictive_model='band_growth'))==(m.ARMS,m.PRIMARY)
