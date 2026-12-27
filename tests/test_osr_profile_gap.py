import numpy as np
import pytest
from experiments.osr import profile_gap as m,field_projector as f
from experiments.osr.score import methods


def test_minimum_joint_loss_ties_and_saturation():
    h=np.array([[9.,3.,9.],[4.,0.,-1.],[7.,5.,4.]])
    v=np.array([[0.,1.,1.],[0.,8.,0.],[1.,2.,8.]])
    expected=h.max(1)+v.max(1)-(h+v).max(1)
    np.testing.assert_allclose(m.deficit(h,v),expected)
    np.testing.assert_allclose(m.deficit(v+37,h-90),expected)
    s=m.adjust(np.full(3,1.1),h,np.stack((v,v,v),axis=1),np.ones((3,3)))
    assert expected[0]==0 and s[0,3]==s[0,0]
    assert (s[:,3]<=s[:,2]).all() and (s[:,2]<=s[:,0]).all()
    assert s[1,3]<0<s[1,2]
    with pytest.raises(ValueError):
        m.deficit(h,v[:,:2])


def test_profile_uses_only_paired_fields_and_reloads_state(tmp_path):
    rng=np.random.default_rng(795)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in f.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=control=None
    q=x[8]
    ids=np.arange(len(q))
    cfg=dict(branch_ref='r78',splits=['s6','s8'])
    dst=tmp_path/'r78/osr'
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
        np.testing.assert_allclose(y[:,4:6],before[:,[4,7]],atol=1.e-10)
        np.testing.assert_allclose(y,m.cached_replay(tmp_path/'r79',cfg,model,ids)[0],atol=1e-10)
        assert model.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(y[0,7])
        with pytest.raises(ValueError):
            m.cached_replay(tmp_path/'r79',cfg,model,ids[::-1])
        with pytest.raises(ValueError):
            f.Membership.load(p)
    assert methods(dict(verifier='device_predictive',predictive_model='profile_gap'))==(m.ARMS,m.PRIMARY)
