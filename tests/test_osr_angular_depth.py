import numpy as np
import pytest

from experiments.osr import angular_depth as m,cohort_offset as old
from experiments.osr.score import methods


def response(x,q,k):
    return m.responses(x@x.transpose(0,2,1),q@x.transpose(0,2,1),(q*q).sum(2),k)


def test_triangle_exchangeability_including_duplicates_and_collinear_points():
    for a,b,c in ((1.,1.,2.),(0.,4.,4.),(0.,0.,0.),(1.,4.,9.),(2.,5.,7.)):
        x=np.asarray([a,b,c])
        angles=m.triangle(x,np.roll(x,1),np.roll(x,2))
        assert angles.sum()==pytest.approx(np.pi)
    rng=np.random.default_rng(811)
    x=rng.normal(size=(2,6,7))
    terms=[response(np.delete(x,i,axis=1),x[:,i:i+1],5) for i in range(6)]
    np.testing.assert_allclose(np.mean(terms,axis=0),0.,atol=1.e-12)


def test_angles_equal_explicit_directions_and_ignore_scale():
    rng=np.random.default_rng(812)
    x=rng.normal(size=(2,15,6))
    q=rng.normal(size=(2,3,6))
    z=response(x,q,5)
    i,j=np.triu_indices(5,1)
    d=x[:,None].reshape(2,1,3,5,6)-q[:,:,None,None]
    d/=np.linalg.norm(d,axis=-1,keepdims=True)
    ref=np.arccos((d[:,:,:,i]*d[:,:,:,j]).sum(-1)).mean(-1)-np.pi/3
    np.testing.assert_allclose(z[:,2:],ref.transpose(1,0,2),atol=1.e-12)
    scale=np.array([.3,5.])[:,None,None]
    np.testing.assert_allclose(z[:,2:],response(scale*x,scale*q,5)[:,2:],atol=1.e-12)
    assert (m.peaks(z)[:,1]>=m.peaks(z)[:,2]).all()


def test_masking_one_template_matches_full_deletion_before_geometry():
    rng=np.random.default_rng(813)
    x=rng.normal(size=(2,20,7))
    q=rng.normal(size=(2,4,7))
    z=response(x,q,4)
    keep=np.arange(20)//4!=1
    np.testing.assert_allclose(np.delete(z,1,axis=2),response(x[:,keep],q,4),atol=1.e-12)
    with pytest.raises(ValueError):
        m.calibration(np.eye(19)[None].repeat(2,axis=0))
    with pytest.raises(ValueError):
        m.peaks(z*np.nan)


def test_depth_registration_and_control(tmp_path):
    rng=np.random.default_rng(814)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in m.band.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    q=x[8]
    model=control=None
    for start,n in [(0,6),(6,8)]:
        def enroll(module,prior,d):
            return module.Membership.register(list(map(str,range(start,n))),
                list(map(str,range(5*start,5*n))),x[start:n,:,:d],prior,
                params if not start else None,space=module.SPACE)
        model=enroll(m,model,m.DEPTH)
        control=enroll(old,control,m.band.branch.DEPTH)
        file=tmp_path/f'{n}.npz'
        model.save(file)
        model=m.Membership.load(file)
        s,h,w,z=model.gate.full(q)
        np.testing.assert_allclose(s[:,4],control.scores(q[:,:m.band.branch.DEPTH],space=old.SPACE)[0][:,6],atol=1e-9)
        assert z.shape==(len(q),4,n)
        assert model.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(s[0,-1])
        with pytest.raises(ValueError):
            old.Membership.load(file)
    assert methods(dict(verifier='device_predictive',predictive_model='angular_depth'))==(m.ARMS,m.PRIMARY)
