import numpy as np
import pytest

from experiments.osr import branch_correlation as b, conditional_recovery as ctl
from experiments.osr.score import methods


def test_correlations_preserve_aligned_channels_and_remove_level():
    import torch
    rng=np.random.default_rng(59)
    x=rng.normal(size=(2,136,64)).astype('f')
    def compute(z):
        a=torch.from_numpy(z.copy())
        return b.correlations(a[:,:72],a[:,72:]).numpy()
    actual=compute(x)
    for i,wave in enumerate(x):
        c=np.corrcoef(wave)
        expected=np.r_[c[:72,:72][np.triu_indices(72,1)],c[72:,72:][np.triu_indices(64,1)],
                       c[:72,72:].flatten()]
        np.testing.assert_allclose(actual[i],expected,atol=3e-7)
    np.testing.assert_allclose(actual,compute(2*x+1.),atol=3e-7)
    np.testing.assert_allclose(actual,compute(x[:,:,::-1]),atol=3e-7)
    changed=x.copy()
    changed[:,72:]=changed[:,72:,::-1]
    other=compute(changed)
    np.testing.assert_allclose(actual[:,:-b.T*b.P],other[:,:-b.T*b.P],atol=3e-7)
    assert np.linalg.norm(actual[:,-b.T*b.P:]-other[:,-b.T*b.P:])>5


def test_selective_old_recovery_and_tie():
    h=np.array([[4.,0.,0.,0.,0.,0.]])
    w=np.zeros((1,3,6))
    w[0,0,0]=1.
    w[0,1,1]=1.
    cut=np.zeros((3,11))
    cut[2,5]=1.
    s=b.step(h,-np.ones((1,5)),4,cut,np.zeros((6,6)),np.zeros(6),[0.,10.],[1.],w)
    assert (s[0]>=0).tolist()==[False,True,True,False,False]
    s=b.step(h[:,::-1],-np.ones((1,5)),4,cut,np.zeros((6,6)),np.zeros(6),[0.,10.],[1.],w)
    assert (s>=0).all()
    with pytest.raises(ValueError):
        b.margins(h,np.zeros((1,3,4)))


def test_prior_controls_and_standalone_state(tmp_path):
    rng=np.random.default_rng(597)
    x=rng.normal(size=(9,5,b.DEPTH,320)).astype('f')*.02
    for j,width in b.w.VIEWS:
        x[:,:,j,width:]=0.
    names=tuple('abcdefghi')
    ids=tuple(map(str,range(45)))
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=reference=None
    for start,n in ((0,6),(6,8)):
        def enroll(module,previous):
            return module.Membership.register(names[start:n],ids[5*start:5*n],
                    x[start:n,:,:module.DEPTH].copy(),previous=previous,
                    params=params if not start else None,space=module.SPACE)
        model=enroll(b,model)
        reference=enroll(ctl,reference)
        q=x[8]
        path=tmp_path/f'{n}.npz'
        model.save(path)
        model=b.Membership.load(path)
        z,h,w=model.gate.trace(q)
        orig=reference.scores(q[:,:ctl.DEPTH].copy(),space=ctl.SPACE)[0]
        np.testing.assert_allclose(z[:,:5],orig[:,[0,1,2,5,7]],atol=1e-9)
        assert w.shape==(len(q),3,n) and h.shape==(len(q),4*n)
        np.testing.assert_allclose(model.scores(q[:1],space=b.SPACE)[0][0],z[0],atol=1e-8)
        with pytest.raises(ValueError):
            model.scores(q,space=ctl.SPACE)
        if start:
            np.testing.assert_array_equal(first,model.gate.centers[:6])
        first=model.gate.centers.copy()
    assert methods({'verifier':'branch_correlation'})==(b.ARMS,b.PRIMARY)
    assert model.verify_one(q[0],space=b.SPACE)['margin']==pytest.approx(z[0,7])
