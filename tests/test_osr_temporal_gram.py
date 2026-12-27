import numpy as np
import pytest
import torch

from experiments.osr import temporal_gram as m,cohort_offset as old
from experiments.osr.score import methods


def test_linear_cka_isometry_and_orthogonal_channel_invariance():
    gen=torch.Generator().manual_seed(801)
    x=torch.randn(3,24,64,generator=gen)
    r=torch.linalg.qr(torch.randn(24,24,generator=gen))[0]
    v=m.temporal(x)
    torch.testing.assert_close(v,m.temporal(2.*(r@x)+torch.randn(3,24,1,generator=gen)),atol=1e-6,rtol=1e-5)
    y=x-x.mean(2,keepdim=True)
    k=y.transpose(1,2)@y
    unit=torch.nn.functional.normalize(k.flatten(1))
    torch.testing.assert_close(v@v.T,unit@unit.T,rtol=1e-5,atol=1e-6)
    assert (v[0]@m.temporal(x.flip(2))[0]).item()<.9
    assert not m.temporal(torch.ones_like(x)).any()
    with pytest.raises(ValueError):
        m.temporal(x[:,:,:32])


def test_branch_path_order_and_time_kernel_blocks():
    rng=np.random.default_rng(802)
    x=np.zeros((6,m.DEPTH,320),dtype='f')
    tail=rng.normal(size=(6,2,2,m.WIDTH)).astype('f')
    x[:,m.branch.DEPTH:]=tail.reshape(6,-1,320)
    k,d=m.grams(x[:2],x[2:])
    a=tail.astype(float)
    a/=np.linalg.norm(a,axis=-1,keepdims=True)
    want=np.einsum('ipbf,jpbf->bij',a[:2],a[2:])/2.
    np.testing.assert_allclose(k[:2],want,atol=1e-11)
    np.testing.assert_allclose(k[2],want.mean(0),atol=1e-11)
    np.testing.assert_allclose(d,1.)
    with pytest.raises(ValueError):
        m.grams(x[:,:m.branch.DEPTH],x)


def test_fresh_temporal_registration_and_control(tmp_path):
    rng=np.random.default_rng(803)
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
        assert z.shape==(len(q),3,n)
        assert model.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(s[0,-1])
        with pytest.raises(ValueError):
            old.Membership.load(file)
    assert methods(dict(verifier='device_predictive',predictive_model='temporal_gram'))==(m.ARMS,m.PRIMARY)
