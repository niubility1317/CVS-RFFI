import numpy as np
import pytest
from experiments.osr import conditional_recovery as t, template_exposure as base
from experiments.osr.score import methods


def test_small_risk_set_and_ties():
    assert t.cutoff(np.array([]),[-10.,3.]).tolist()==[3.,0.,0.,0.]
    x=t.cutoff(np.array([1.,2.,3.]),[0.,8.])
    assert x[0]>3 and x[3]==0
    assert t.cutoff(np.arange(101.),[-1.,200.])[3]==2
    assert t.cutoff(np.ones(101),[0.,5.])[3]==0
    assert t.cutoff(np.arange(10.),[11.,25.])[0]==11.
    with pytest.raises(ValueError):
        t.cutoff(np.array([np.nan]),[0.,1.])


def test_previous_histories_stay_separate():
    h=np.array([[5.,0.,0.,0.,0.,0.],[4.,1.,0.,0.,0.,0.]])
    states=-np.ones((2,6))
    cut=np.zeros((3,11))
    cut[2,5]=1.
    def advance(p,w):
        return t.step(h,p,4,cut,np.zeros((6,6)),np.zeros(6),[0.,10.],[w])
    x=advance(states,1.)
    assert (x[:,3]<0).all() and (x[:,5]>=0).all()
    y=advance(x,10.)
    assert (y[:,3]<0).all() and (y[:,5]>=0).all()
    # Swapping the two previous margins swaps only their history outcomes.
    x[:,[3,5]]=x[:,[5,3]]
    z=advance(x,10.)
    assert (z[:,3]>=0).all() and (z[:,5]<0).all()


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
        assert np.all((scores[:,6]<0)|(scores[:,7]>=0))
        assert np.all((scores[:,6]<0)|(scores[:,5]>=0))
        assert np.all((scores[:,7]<0)|(scores[:,2]>=0))
        _,total,allowed,used=model.gate.params[f'wait_{n}']
        assert used<=allowed==total//50
    assert (model.gate.audit[:,:,3]<=model.gate.audit[:,:,2]).all()
    assert methods({'verifier':'conditional_recovery'})==(t.ARMS,t.PRIMARY)
    assert model.verify_one(q[0],space=t.SPACE)['margin']==pytest.approx(scores[0,7])
    with pytest.raises(ValueError):
        t.cached_evidence(tmp_path/'now',cfg,model,qids[::-1])
    with pytest.raises(ValueError):
        t.Membership.register(names[8:],ids[40:],x[8:],previous=model,params=params,space=t.SPACE)
