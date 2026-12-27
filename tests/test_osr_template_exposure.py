import numpy as np
import pytest

from experiments.osr import axis_transfer as anchor, template_exposure as t
from experiments.osr.score import methods


def test_bias_excludes_probe_and_missing_template():
    rng=np.random.default_rng(55)
    x=rng.normal(size=(5,9,9))
    change=x.copy()
    change[:,3,:]+=100.
    np.testing.assert_array_equal(t.shifts(change,3),t.shifts(x,3))
    change[:,:,3]+=100.
    np.testing.assert_array_equal(t.shifts(change,3,True),t.shifts(x,3,True))
    keep=np.arange(9)!=3
    np.testing.assert_allclose(t.shifts(x,3,True)[:,keep],t.shifts(x[:,keep][:,:,keep]),atol=1e-12)
    np.testing.assert_allclose(t.shifts(x),t.shifts(np.repeat(x,3,axis=0)),atol=1e-12)
    np.testing.assert_allclose(t.shifts(np.zeros_like(x)),0,atol=1e-12)


def test_equal_and_weighted_competition_have_different_confidence():
    h=np.zeros((5,6,6))
    h[:,:,2] += 5
    a=t.shifts(h)
    assert np.all(a[:,2]<0) and np.all(a[:,0]>0)
    b=t.shifts(h-50)
    np.testing.assert_allclose(a[0],b[0],atol=1e-12)
    np.testing.assert_allclose(b[1],0.,atol=1e-12)


def test_prefix_replay_state_and_immutable_candidate_order(tmp_path):
    rng=np.random.default_rng(151)
    x=rng.normal(size=(9,5,55,320)).astype('f')*.025
    for j,width in t.w.VIEWS:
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
        reference=enroll(anchor.Membership,reference)
        q=x[:2,0]
        prior,raw=reference.scores(q,space=t.SPACE)
        np.savez(parent/f'pred-{n}.npz',ids=qids,arms=anchor.ARMS,space=t.SPACE,names=names[:n],
                 split=f'm{n}',evidence=raw)
        p=tmp_path/f'{n}.npz'
        model.save(p)
        model=t.Membership.load(p)
        scores=model.scores(q,space=t.SPACE)[0]
        cached=t.cached_evidence(tmp_path/'now',cfg,model,qids)[0]
        np.testing.assert_allclose(scores,cached,atol=1e-9)
        np.testing.assert_allclose(scores[:,:4],prior[:,[0,1,4,5]],atol=1e-9)
        if start:
            np.testing.assert_array_equal(before,model.gate.params['shift_6'])
        before=model.gate.params['shift_6'].copy()
    assert (model.gate.audit[:,:,3]<=model.gate.audit[:,:,2]).all()
    assert methods({'verifier':'template_exposure'})==(t.ARMS,t.PRIMARY)
    assert model.verify_one(q[0],space=t.SPACE)['margin']==pytest.approx(scores[0,7])
    with pytest.raises(ValueError):
        t.cached_evidence(tmp_path/'now',cfg,model,qids[::-1])
    with pytest.raises(ValueError):
        t.Membership.register(names[8:],ids[40:],x[8:],previous=model,params=params,space=t.SPACE)
