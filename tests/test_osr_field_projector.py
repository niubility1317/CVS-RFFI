import numpy as np
import pytest
from scipy.special import softmax

from experiments.osr import field_projector as m,cohort_offset as old
from experiments.osr.score import methods


def test_binwise_gain_cancellation_and_frobenius_isometry():
    rng=np.random.default_rng(781)
    u=rng.normal(size=(5,3,12))+1j*rng.normal(size=(5,3,12))
    factor=rng.normal(size=(5,1,12))+1j*rng.normal(size=(5,1,12))
    packed=m.pack(u)
    np.testing.assert_allclose(m.pack(u*factor),packed,atol=1.e-13)
    unit=u/np.linalg.norm(u,axis=1,keepdims=True)
    explicit=unit[:,:,None,:]*unit[:,None,:,:].conj()
    expected=np.einsum('aijk,bijk->ab',explicit,explicit.conj()).real
    np.testing.assert_allclose(packed@packed.T,expected,atol=1.e-12)
    np.testing.assert_allclose(np.diag(expected),12.)
    with pytest.raises(ValueError):
        m.pack(u[:,:,:11])


def test_stf_and_tail_alignment_observe_same_field():
    rng=np.random.default_rng(782)
    x=rng.normal(size=(3,2,256))
    delayed=np.roll(x,24,axis=-1)
    np.testing.assert_allclose(m.descriptor(x,0),m.descriptor(delayed,24),atol=1e-6)
    x[:,:,230:]*=10
    np.testing.assert_allclose(m.descriptor(x,0),m.descriptor(delayed,24),atol=1e-6)


def test_same_id_normalizer_matches_explicit_permutation_average():
    rng=np.random.default_rng(783)
    h=rng.normal(size=(7,6))
    z=rng.normal(size=(7,3,6))
    rule=rng.normal(size=(3,3))
    control=rng.normal(size=7)
    out=m.adjust(control,h,z,rule)
    p=softmax(h,axis=1)[:,None,:]
    q=softmax(z*rule[2,:,None],axis=2)
    product=(p*q).sum(2)
    null=np.mean([(p*np.roll(q,i,axis=2)).sum(2) for i in range(6)],axis=0)
    np.testing.assert_allclose(out[:,1:]-control[:,None],(product-null)/(product+null),atol=1.e-12)
    np.testing.assert_allclose(m.adjust(control,h,z+10,rule),out,atol=1.e-12)


def test_fresh_three_window_registration_and_control(tmp_path):
    rng=np.random.default_rng(784)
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
    assert methods(dict(verifier='device_predictive',predictive_model='field_projector'))==(m.ARMS,m.PRIMARY)
