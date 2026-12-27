import numpy as np
import pytest
from experiments.osr import angular_offset as m,angular_depth as f
from experiments.osr.score import methods


def test_incomplete_two_way_fit_recovers_column_shift():
    rng=np.random.default_rng(821)
    for n in (3,5,26):
        a,b=rng.normal(size=(2,n))
        s=4.+a[:,None]+b
        np.fill_diagonal(s,1e6)
        np.testing.assert_allclose(m.template_bias(s),b-b.mean(),atol=1e-12)
    with pytest.raises(ValueError):
        m.template_bias(np.ones((2,2)))


def test_fully_centered_margin_cancels_both_offsets():
    rng=np.random.default_rng(822)
    z=rng.normal(size=(11,4,7))
    b=rng.normal(size=7)
    z1=z+rng.normal(size=(11,1,1))+b
    a=m.peaks(z,np.zeros_like(b))
    c=m.peaks(z1,b-b.mean())
    np.testing.assert_allclose(c[:,2],a[:,2],atol=1e-12)
    assert not np.allclose(c[:,0],a[:,0])
    assert not np.allclose(c[:,1],a[:,1])


def test_hidden_device_does_not_affect_other_templates():
    rng=np.random.default_rng(823)
    x=rng.normal(size=(2,24,12))
    keep=np.arange(6)!=3
    reduced=x[:,np.repeat(keep,4)]
    u=m.structure(x@x.transpose(0,2,1),4)
    v=m.structure(reduced@reduced.transpose(0,2,1),4)
    np.testing.assert_allclose(m.template_bias(u[keep][:,keep]),m.template_bias(v),atol=1.e-12)


def test_replay_and_load(tmp_path):
    rng=np.random.default_rng(824)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in f.band.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=control=None
    q=x[8]
    ids=np.arange(len(q))
    cfg=dict(branch_ref='r81',splits=['s6','s8'])
    dst=tmp_path/'r81/osr'
    dst.mkdir(parents=True)
    for start,n in ((0,6),(6,8)):
        def enroll(module,prev):
            return module.Membership.register(list(map(str,range(start,n))),
                list(map(str,range(5*start,5*n))),x[start:n],prev,
                params if not start else None,space=module.SPACE)
        model=enroll(m,model)
        control=enroll(f,control)
        before,h,w,z=control.gate.full(q)
        np.savez(dst/f'pred-{n}.npz',names=control.names,ids=ids,space=f.SPACE,arms=f.ARMS,
                 split=f's{n}',evidence=h,witness=w,predictive=z)
        p=tmp_path/f'{n}.npz'
        model.save(p)
        model=m.Membership.load(p)
        y=model.scores(q,space=m.SPACE)[0]
        np.testing.assert_allclose(y[:,4],before[:,4],atol=1.e-10)
        np.testing.assert_allclose(y,m.cached_replay(tmp_path/'r82',cfg,model,ids)[0],atol=1e-10)
        assert model.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(y[0,7])
        with pytest.raises(ValueError):
            m.cached_replay(tmp_path/'r82',cfg,model,ids[::-1])
        with pytest.raises(ValueError):
            f.Membership.load(p)
    assert methods(dict(verifier='device_predictive',predictive_model='angular_offset'))==(m.ARMS,m.PRIMARY)
