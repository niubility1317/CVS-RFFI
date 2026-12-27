import numpy as np
import pytest
import torch
from experiments.osr import phase_anchor as m,cohort_offset as old
from experiments.osr.score import methods


def test_harmonic_convention_and_joint_rotation():
    rng=np.random.default_rng(861)
    v=rng.normal(size=(8,3,m.branch.WIDTH+m.CHANNELS*64)).astype('f')
    iq=rng.normal(size=(3,2,256)).astype('f')
    y=m.reduce_views(torch.from_numpy(v)).numpy()
    coeff=np.fft.fft(v[:,:,m.branch.WIDTH:],axis=0)[1]/8.
    np.testing.assert_allclose(y[:,m.branch.WIDTH:],np.column_stack((coeff.real,coeff.imag)),atol=3.e-7)
    np.testing.assert_allclose(y[:,:m.branch.WIDTH],v[:,:,:m.branch.WIDTH].mean(0),atol=3.e-7)
    first=m.anchored(iq,y[:,m.branch.WIDTH:],True)
    rotated=m.reduce_views(torch.from_numpy(np.roll(v,-3,axis=0))).numpy()
    z=(iq[:,0]+1j*iq[:,1])*np.exp(3j*np.pi/4)
    np.testing.assert_allclose(first,m.anchored(np.stack((z.real,z.imag),1),rotated[:,m.branch.WIDTH:],True),
                               atol=6.e-7)
    assert not m.anchored(np.zeros_like(iq),y[:,m.branch.WIDTH:],False).any()
    with pytest.raises(ValueError):
        m.reduce_views(torch.from_numpy(v[:7]))


def test_magnitude_control_loses_phase_and_real_kernel_preserves_it():
    rng=np.random.default_rng(862)
    x=rng.normal(size=(3,m.DEPTH,320)).astype('f')
    y=x.copy()
    y[:,m.branch.DEPTH:]*=-1.
    k,d=m.grams(x,y)
    np.testing.assert_allclose(d,1.,atol=1.e-10)
    np.testing.assert_allclose(k[0].diagonal(),1.,atol=1.e-10)
    np.testing.assert_allclose(k[1].diagonal(),-1.,atol=1.e-10)
    with pytest.raises(ValueError):
        m.vectors(x[:,:m.branch.DEPTH])


def test_fresh_phase_registration_and_control(tmp_path):
    rng=np.random.default_rng(863)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in m.branch.w.VIEWS:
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
        control=enroll(old,control,m.branch.DEPTH)
        file=tmp_path/f'{n}.npz'
        model.save(file)
        model=m.Membership.load(file)
        s,h,w,z=model.gate.full(q)
        np.testing.assert_allclose(s[:,4],control.scores(q[:,:m.branch.DEPTH],space=old.SPACE)[0][:,6],atol=1e-9)
        assert z.shape==(len(q),2,n)
        assert model.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(s[0,-1])
        with pytest.raises(ValueError):
            old.Membership.load(file)
    assert methods(dict(verifier='device_predictive',predictive_model='phase_anchor'))==(m.ARMS,m.PRIMARY)
