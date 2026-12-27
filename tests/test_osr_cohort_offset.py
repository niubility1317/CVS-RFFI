import numpy as np
import pytest
from scipy.special import softmax

from experiments.osr import cohort_offset as p, branch_correlation as b, cohort_preference as old
from experiments.osr.score import methods


def test_estimator_ignores_own_response_and_respects_order():
    rng=np.random.default_rng(671)
    h=rng.normal(size=(5,11,11))
    rule=np.array([[0,0,0,1,0],[.2,.3,-.4,1.,1.2]])
    offset=p.estimate(h,rule)
    assert np.all(offset>0.)
    h[:,np.arange(11),np.arange(11)]=1000.
    np.testing.assert_array_equal(p.estimate(h,rule),offset)
    order=rng.permutation(11)
    np.testing.assert_allclose(p.estimate(h[:,order][:,:,order],rule),offset[order])
    np.testing.assert_allclose(p.estimate(h+33.,rule),offset)
    np.testing.assert_allclose(p.estimate(h,rule*0.),0.,atol=1e-12)
    with pytest.raises(ValueError):
        p.estimate(h[:4],rule)


def test_control_columns_and_exact_identity():
    rng=np.random.default_rng(672)
    n=8
    rule=np.array([[0.,1.,0.,1.,1.],[.4,.9,-.1,1.,.7]])
    h,w=rng.normal(size=(2,18,n))
    h[0]=1.
    h[1,:2]=9.
    offset=p.estimate(rng.normal(size=(5,n,n)),rule)
    s=p.increments(h,w,rule,offset)
    prior=old.increments(h,w,rule,(1.-np.eye(n))/(n-1))
    np.testing.assert_allclose(s[:,:2],prior[:,1:3],atol=1e-12)
    np.testing.assert_allclose(s[:,1]-s[:,3],offset.mean())
    for i,(x,z) in enumerate(zip(h,w)):
        delta=[]
        for j in np.flatnonzero(x==max(x)):
            left=softmax(-.4*.7*np.delete(x,j))
            right=softmax(.7*np.delete(z,j))
            delta.append(np.log((n-1)*(left@right)))
        assert s[i,2]-s[i,0]==pytest.approx(np.mean(delta),abs=1.e-11)
    tied=p.increments(h,w*0,rule,offset)
    np.testing.assert_allclose(tied[:,0],tied[:,2],atol=1e-12)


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
        cached=p.cached_replay(tmp_path/'r67',cfg,model,qids)[0]
        np.testing.assert_allclose(s,cached,atol=1e-9)
        assert model.gate.params[f'mix_{n}'].shape==(2,5)
        np.testing.assert_allclose(s[:1],model.scores(q[:1],space=b.SPACE)[0],atol=1e-8)
        with pytest.raises(ValueError):
            p.cached_replay(tmp_path/'r67',cfg,model,qids[::-1])
        if start:
            np.testing.assert_array_equal(first,model.gate.params['offset_6'])
        first=model.gate.params['offset_6'].copy()
    assert methods({'verifier':'cohort_offset'})==(p.ARMS,p.PRIMARY)
    assert model.verify_one(q[1],space=p.SPACE)['margin']==pytest.approx(s[1,7])
    with np.load(path,allow_pickle=False) as data:
        content=dict(data)
    content['offset_8'][0]=np.nan
    bad=tmp_path/'wrong.npz'
    np.savez(bad,**content)
    with pytest.raises(ValueError,match='enrollment offset'):
        p.Membership.load(bad)
