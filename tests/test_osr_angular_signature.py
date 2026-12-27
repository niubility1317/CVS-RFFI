import numpy as np
import pytest
from experiments.osr import angular_signature as m,angular_depth as f
from experiments.osr.score import methods


def test_known_gain_reconstructed_without_in_sample_diagonal():
    rng=np.random.default_rng(831)
    r=rng.normal(size=(7,7))
    original=m.signatures(r)
    np.fill_diagonal(r,-10.)
    np.testing.assert_allclose(original,m.signatures(r))
    t,u=original[1:8],original[8:]
    np.testing.assert_allclose(np.diag(t),np.diag(u))
    np.testing.assert_allclose(original.sum(1),0.,atol=1e-13)
    np.fill_diagonal(r,0.)
    np.testing.assert_allclose(u,m.remove_mean(r-original[0]))


def test_gaussian_improvement_and_control_equivalence():
    rng=np.random.default_rng(832)
    z=rng.normal(size=(13,4,6))
    p=m.signatures(rng.normal(size=(6,6)))
    a=m.evidence(z,p)
    x=m.remove_mean(z[:,2:].mean(1)-p[0])
    np.testing.assert_allclose(m.peaks(z,p)[:,0],m.center.peaks(z,p[0])[:,-1])
    np.testing.assert_allclose(a[:,2],.5*((x*x).sum(1)[:,None]-((x[:,None]-p[7:])**2).sum(2)))
    np.testing.assert_allclose(m.evidence(z+5.,p),a,atol=1.e-12)
    with pytest.raises(ValueError):
        m.evidence(z,p[1:])


def test_reference_calibration_reproduced():
    rng=np.random.default_rng(833)
    x=rng.normal(size=(2,30,8))
    K=x@x.transpose(0,2,1)
    rules,model=m.calibration(K)
    ref,bias=m.center.calibration(K)
    np.testing.assert_allclose(rules[:,0],ref[:,-1],atol=1e-10)
    np.testing.assert_allclose(model[0],bias)


def test_replay_and_load(tmp_path):
    rng=np.random.default_rng(834)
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
        np.testing.assert_allclose(y,m.cached_replay(tmp_path/'r83',cfg,model,ids)[0],atol=1e-10)
        assert model.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(y[0,7])
        with pytest.raises(ValueError):
            m.cached_replay(tmp_path/'r83',cfg,model,ids[::-1])
        with pytest.raises(ValueError):
            f.Membership.load(p)
    assert methods(dict(verifier='device_predictive',predictive_model='angular_signature'))==(m.ARMS,m.PRIMARY)
