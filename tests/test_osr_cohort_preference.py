import numpy as np
import pytest

from experiments.osr import cohort_preference as p, branch_correlation as b, cohort_agreement as old
from experiments.osr.score import methods


def test_preference_omits_peak_and_probe_own_template():
    rng=np.random.default_rng(6601)
    w=rng.normal(size=(5,9,9))
    profile=p.preferences(w,1.2)
    np.testing.assert_allclose(profile.sum(1),1.)
    assert np.all(profile.diagonal()==0)
    w[:,np.arange(9),np.arange(9)]=500.
    np.testing.assert_array_equal(p.preferences(w,1.2),profile)
    w[:,3,:]-=170.
    w[:,:,3]+=200.
    np.testing.assert_array_equal(p.preferences(w,1.2)[3],profile[3])
    with pytest.raises(ValueError):
        p.preferences(w[:4],1.2)


def test_alignment_with_uniform_null_and_template_reordering():
    rng=np.random.default_rng(6602)
    h,w=rng.normal(size=(2,17,11))
    h[:2,:]=2.
    rule=np.array([[0.,1.,0.,1.,1.],[.3,.9,-.1,1.,.7]])
    empty=p.preferences(np.zeros((5,11,11)),1.)
    v=p.increments(h,w,rule,empty)
    np.testing.assert_allclose(v[:,2],v[:,3],atol=1e-12)
    np.testing.assert_allclose(v[:,:2],old.increments(h,w,rule)[:,[0,3]])
    profile=p.preferences(rng.normal(size=(5,11,11)),.7)
    order=rng.permutation(11)
    a=p.increments(h[:,order],w[:,order],rule,profile[order][:,order])
    np.testing.assert_allclose(a,p.increments(h,w,rule,profile),atol=1e-12)
    np.testing.assert_allclose(a[:2,2:],np.repeat(a[:2,:1],2,axis=1),atol=1e-12)
    uniform=p.increments(h,w*0.,rule,profile)
    np.testing.assert_allclose(uniform[:,2],uniform[:,0],atol=1e-12)
    np.testing.assert_allclose(p.increments(h,w,rule*0.,empty),0.,atol=1e-12)


def test_cached_and_online_histories(tmp_path):
    rng=np.random.default_rng(64)
    x=rng.normal(size=(9,5,p.DEPTH,320)).astype('f')*.02
    for j,width in b.w.VIEWS:
        x[:,:,j,width:]=0.
    names=tuple('abcdefghi')
    ids=tuple(map(str,range(45)))
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=reference=None
    cfg=dict(branch_ref='r59',splits=['s6','s8'])
    folder=tmp_path/'r59/osr'
    folder.mkdir(parents=True)
    qids=np.arange(5)
    q=x[8]
    for start,n in ((0,6),(6,8)):
        def enroll(module,previous):
            return module.Membership.register(names[start:n],ids[5*start:5*n],
                    x[start:n],previous=previous,params=params if not start else None,space=p.SPACE)
        model=enroll(p,model)
        reference=enroll(b,reference)
        base,h,v=reference.gate.trace(q)
        np.savez(folder/f'pred-{n}.npz',ids=qids,space=b.SPACE,names=names[:n],arms=b.ARMS,
                 split=f's{n}',evidence=h,witness=v)
        path=tmp_path/f'{n}.npz'
        model.save(path)
        model=p.Membership.load(path)
        s=model.scores(q,space=p.SPACE)[0]
        np.testing.assert_allclose(s[:,:4],base[:,[0,1,2,6]],atol=1e-9)
        cached=p.cached_replay(tmp_path/'r66',cfg,model,qids)[0]
        np.testing.assert_allclose(s,cached,atol=1e-9)
        assert model.gate.params[f'mix_{n}'].shape==(2,5)
        np.testing.assert_allclose(s[:1],model.scores(q[:1],space=b.SPACE)[0],atol=1e-8)
        with pytest.raises(ValueError):
            p.cached_replay(tmp_path/'r66',cfg,model,qids[::-1])
        if start:
            np.testing.assert_array_equal(first,model.gate.params['preference_6'])
        first=model.gate.params['preference_6'].copy()
    assert methods({'verifier':'cohort_preference'})==(p.ARMS,p.PRIMARY)
    assert model.verify_one(q[1],space=p.SPACE)['margin']==pytest.approx(s[1,7])
    with np.load(path,allow_pickle=False) as data:
        content=dict(data)
    content['preference_8'][0,0]=1.
    bad=tmp_path/'wrong.npz'
    np.savez(bad,**content)
    with pytest.raises(ValueError,match='template probabilities'):
        p.Membership.load(bad)
