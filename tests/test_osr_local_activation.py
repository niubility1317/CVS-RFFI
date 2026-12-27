import numpy as np
import pytest
from experiments.osr import local_activation as m,cohort_offset as old
from experiments.osr.score import methods


def test_same_repeated_positions_after_path_delay_and_offset():
    rng=np.random.default_rng(851)
    base=rng.normal(size=(3,m.CHANNELS,64))
    raw=np.roll(base,6,axis=2)+rng.normal(size=(3,m.CHANNELS,1))
    a=m.patches(base,True)
    np.testing.assert_allclose(a,m.patches(raw,False),atol=1.e-12)
    ref=np.stack([base[:,:,10+i:45:5].mean(2) for i in range(5)],2)
    np.testing.assert_allclose(a[:,:,:5],ref-ref.mean(2,keepdims=True),atol=1.e-12)
    base[:,:,10:45]=0
    np.testing.assert_allclose(a[:,:,5:],m.patches(base,True)[:,:,5:])
    with pytest.raises(ValueError):
        m.patches(raw[:,:,:63],False)


def test_kernel_keeps_order_and_equal_branch_weights():
    rng=np.random.default_rng(852)
    x=rng.normal(size=(4,m.DEPTH,320)).astype('f')
    y=x.copy()
    blocks=y[:,m.branch.DEPTH:].reshape(4,-1)[:,:2*m.WIDTH].reshape(4,2,m.CHANNELS,17)
    blocks[:,1,:m.branch.T,:5]*=-1.
    k,d=m.grams(x,y)
    np.testing.assert_allclose(d,1.,atol=1.e-10)
    np.testing.assert_allclose(k[0].diagonal(),.5,atol=1.e-10)
    np.testing.assert_allclose(k[1].diagonal(),1.,atol=1.e-10)
    z=np.array([[[.9,.2],[.3,.8]]])
    np.testing.assert_allclose(m.peaks(z),[[.9,.8,.6]])


def test_fresh_patch_registration_and_control(tmp_path):
    rng=np.random.default_rng(853)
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
    assert methods(dict(verifier='device_predictive',predictive_model='local_activation'))==(m.ARMS,m.PRIMARY)
