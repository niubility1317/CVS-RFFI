import numpy as np
import pytest

from experiments.osr import reciprocal_review as t, template_exposure as base
from experiments.osr.score import methods


def test_off_winner_profile_and_deletion_limits():
    rng=np.random.default_rng(5701)
    h=rng.normal(size=(11,6))
    shift=rng.normal(size=6)
    ref=rng.normal(size=(6,6))
    out=t.corroboration(h,ref,shift)
    for i,row in enumerate(h):
        win=row.argmax()
        other=np.arange(6)!=win
        expected=row[win]-np.log1p(np.exp(row[other]).sum())
        z=[]
        for k in np.where(other)[0]:
            m=np.mean([ref[a,k] for a in range(6) if a!=k and a!=win])
            z.append((ref[win,k]-m,row[k]-shift[k]-m))
        expected+=2*np.corrcoef(np.array(z).T)[0,1]
        assert expected==pytest.approx(out[i])
    changed=ref.copy()
    np.fill_diagonal(changed,1e4)
    np.testing.assert_allclose(t.corroboration(h,changed,shift),out,atol=1e-10)
    working,budget=t.limits(np.arange(130),np.ones(130)*5)
    assert working[1]>5 and budget.tolist()==[2,2,0]
    with pytest.raises(ValueError):
        t.limits(np.array([np.nan]),np.array([0.]))


def test_recovery_and_retention_are_distinct():
    h=np.array([[10.,1.,0.,0.,0.,0.],[2.,1.,0.,0.,0.,0.],[0.,0.,0.,0.,0.,10.]])
    prev=np.broadcast_to(np.array([-1.,1.,-1.])[:,None],(3,6))
    cut=np.zeros((3,11))
    cut[1,0]=-2.
    cut[2,5]=1.
    y=t.step(h,prev,4,cut,np.zeros((6,6)),np.zeros(6),[2.,4.])
    np.testing.assert_array_equal(y[:,[1,3,4,5]]>=0,
       [[False,True,False,True],[True,True,False,False],[True,True,True,True]])
    cut[1,0]=20
    assert (t.step(h,prev,4,cut,np.zeros((6,6)),np.zeros(6),[2.,4.])<0).all()


def test_prefix_replay_state_and_immutable_candidate_order(tmp_path):
    rng=np.random.default_rng(151)
    x=rng.normal(size=(9,5,55,320)).astype('f')*.025
    for j,width in base.w.VIEWS:
        x[:,:,j,width:]=0.
    ids=tuple(map(str, range(45)))
    names=tuple('abcdefghi')
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=reference=None
    cfg=dict(axis_ref='parent',splits=['m6','m8'])
    qids=np.array(['a1','b2'])
    parent=tmp_path/'parent/osr'
    parent.mkdir(parents=True)
    for start,n in ((0,6),(6,8)):
        def enroll(cls,old):
            return cls.register(names[start:n],ids[5*start:5*n],x[start:n],previous=old,
                                params=params if not start else None,space=t.SPACE)
        model=enroll(t.Membership,model)
        reference=enroll(base.Membership,reference)
        q=x[:2,0]
        prior,raw=reference.scores(q,space=t.SPACE)
        raw=raw.reshape(2,4,n)[:,:2].repeat(2,axis=1).reshape(2,-1)
        np.savez(parent/f'pred-{n}.npz',ids=qids,arms=['quartet','q','combined','c','center','e','reliable','r'],space=t.SPACE,names=names[:n],
                 split=f'm{n}',evidence=raw)
        p=tmp_path/f'{n}.npz'
        model.save(p)
        model=t.Membership.load(p)
        scores=model.scores(q,space=t.SPACE)[0]
        cached=t.cached_evidence(tmp_path/'now',cfg,model,qids)[0]
        np.testing.assert_allclose(scores,cached,atol=1e-9)
        np.testing.assert_allclose(scores[:,:4],prior[:,[0,1,6,7]],atol=1e-9)
        if start:
            np.testing.assert_array_equal(before,model.gate.params['ref_6'])
        before=model.gate.params['ref_6'].copy()
        assert (model.gate.params[f'budget_{n}'][1:]<=5*n//50).all()
        base_pass=scores[:,3]>=0
        assert np.all(~base_pass|(scores[:,5]>=0)) and np.all((scores[:,6]<0)|base_pass)
        assert np.all((scores[:,7]<0)|(scores[:,5]>=0)) and np.all((scores[:,6]<0)|(scores[:,7]>=0))
    assert (model.gate.audit[:,:,3]<=model.gate.audit[:,:,2]).all()
    assert methods({'verifier':'reciprocal_review'})==(t.ARMS,t.PRIMARY)
    assert model.verify_one(q[0],space=t.SPACE)['margin']==pytest.approx(scores[0,7])
    with pytest.raises(ValueError):
        t.cached_evidence(tmp_path/'now',cfg,model,qids[::-1])
    with pytest.raises(ValueError):
        t.Membership.register(names[8:],ids[40:],x[8:],previous=model,params=params,space=t.SPACE)
