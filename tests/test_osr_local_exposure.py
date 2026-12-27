import numpy as np
import pytest

from experiments.osr import local_exposure as t, template_exposure as base
from experiments.osr.score import methods


def test_held_out_risk_and_query_isolation():
    rng=np.random.default_rng(563)
    x=rng.normal(size=(5,9,9))
    q=rng.normal(size=(68,9))
    out=t.offsets(x,q)
    np.testing.assert_allclose(out[0,0],base.shifts(x)[1],atol=1e-12)
    changed=q.copy()
    changed[:,3]+=100
    np.testing.assert_allclose(t.offsets(x,changed)[1,:,3],out[1,:,3],atol=1e-12)
    np.testing.assert_allclose(t.offsets(x,q[5]+20),out[:,5],atol=1e-12)
    order=rng.permutation(9)
    np.testing.assert_allclose(t.offsets(x[:,order][:,:,order],q[:,order]),out[:,:,order],atol=1e-12)
    keep=np.arange(9)!=3
    changed=x.copy()
    changed[:,3]+=99
    np.testing.assert_array_equal(t.offsets(x,q,3),t.offsets(changed,q,3))
    changed[:,:,3]+=99
    np.testing.assert_allclose(t.offsets(changed,q,3,True)[:,:,keep],
                               t.offsets(x[:,keep][:,:,keep],q[:,keep]),atol=1e-12)
    # A completely tied neighborhood must reproduce the global weighted correction.
    tied=np.broadcast_to(x[:,:1],x.shape)
    a=t.offsets(tied,tied.mean(0))
    np.testing.assert_allclose(a[1],a[0],atol=1e-12)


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
        np.testing.assert_allclose(scores[:,:6],prior[:,[0,1,2,3,6,7]],atol=1e-9)
        if start:
            np.testing.assert_array_equal(before,model.gate.params['profile_6'])
        before=model.gate.params['profile_6'].copy()
    assert (model.gate.audit[:,:,3]<=model.gate.audit[:,:,2]).all()
    assert methods({'verifier':'local_exposure'})==(t.ARMS,t.PRIMARY)
    assert model.verify_one(q[0],space=t.SPACE)['margin']==pytest.approx(scores[0,7])
    with pytest.raises(ValueError):
        t.cached_evidence(tmp_path/'now',cfg,model,qids[::-1])
    with pytest.raises(ValueError):
        t.Membership.register(names[8:],ids[40:],x[8:],previous=model,params=params,space=t.SPACE)
