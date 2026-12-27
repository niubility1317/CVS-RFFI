import numpy as np
import pytest
import torch
from experiments.osr import six_response as m,partial_identity as old, fusion
from experiments.osr.score import methods


def test_combined_encoding_exactly_preserves_three_separate_packets(monkeypatch):
    rng=np.random.default_rng(871)
    iq=[rng.normal(size=(2,2,256)).astype('f') for _ in range(2)]
    states=[torch.from_numpy(rng.normal(size=(8,2,m.branch.WIDTH+m.WIDTH)).astype('f')) for _ in range(2)]
    monkeypatch.setattr(fusion,'features',lambda a,b,x:np.zeros((len(x),21,320)))
    def encoder(fun):
        def call(x,recovered):
            return None,None,fun(states[int(recovered)]).numpy()
        return call
    whole=m.extract(*iq,encoder(m.reduce_views))
    original=[m.band.extract(*iq,encoder(lambda v:v[:,:,:m.branch.WIDTH].mean(0))),
              m.patch.extract(*iq,encoder(lambda v:v.mean(0))),
              m.anchor.extract(*iq,encoder(m.anchor.reduce_views))]
    for actual,expected in zip(m.blocks(whole),original,strict=True):
        np.testing.assert_allclose(actual,expected,atol=1.e-6)


def test_each_kernel_selecting_independently_can_overstate_the_joint_response():
    z=np.tile(np.eye(3),(2,1))[None]
    np.testing.assert_allclose(m.peaks(z),[[.5,1.,1./3.]])
    np.testing.assert_allclose(m.peaks(z[:,:,::-1]),m.peaks(z))
    with pytest.raises(ValueError):
        m.peaks(z[:,:5])


def test_joint_registration_and_original_r76(tmp_path):
    rng=np.random.default_rng(873)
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
        control=enroll(old,control,old.DEPTH)
        file=tmp_path/f'{n}.npz'
        model.save(file)
        model=m.Membership.load(file)
        s,h,w,z=model.gate.full(q)
        indices=[old.ARMS.index(v) for v in m.ARMS[4:6]]
        assert indices==[4,7]
        np.testing.assert_allclose(s[:,4:6],control.scores(q[:,:old.DEPTH],space=old.SPACE)[0][:,indices],atol=1e-9)
        assert z.shape==(len(q),6,n)
        assert model.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(s[0,-1])
        with pytest.raises(ValueError):
            old.Membership.load(file)
    assert methods(dict(verifier='device_predictive',predictive_model='six_response'))==(m.ARMS,m.PRIMARY)
