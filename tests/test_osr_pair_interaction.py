import numpy as np
import pytest
from scipy.special import softmax

from experiments.osr import pair_interaction as p, branch_correlation as b
from experiments.osr.score import methods


def test_matched_support_episodes_and_device_order():
    rng=np.random.default_rng(6901)
    scores=rng.normal(size=(5,8,8))
    pos,neg=p.moments(scores)
    np.testing.assert_allclose([pos.sum(),neg.sum()],1.)
    seq=rng.permutation(8)
    np.testing.assert_allclose(p.moments(scores[:,seq][:,:,seq]),np.stack([pos,neg])[:,seq][:,:,seq])
    scores[:,np.arange(8),np.arange(8)]+=100.
    a,b0=p.moments(scores)
    np.testing.assert_array_equal(b0,neg)
    assert np.trace(a)>.999
    with pytest.raises(ValueError):
        p.moments(scores[:4])


def test_pure_interaction_ignores_single_template_and_diagonal_effects():
    rng=np.random.default_rng(6902)
    a=rng.normal(size=(9,9))
    a+=a.T
    bias=rng.normal(size=9)
    corrected=p.interaction(a)
    np.testing.assert_allclose(corrected.sum(1),0.,atol=1.e-12)
    np.testing.assert_allclose(np.diag(corrected),0.)
    np.testing.assert_allclose(p.interaction(a+bias[:,None]+bias[None,:]+2.+np.diag(bias)),corrected,atol=1.e-12)
    prob=p.moments(rng.normal(size=(5,9,9)))
    h=rng.normal(size=(14,9))
    full,add,pure=p.evidence(h,prob).T
    np.testing.assert_allclose(full,add+pure,atol=1.e-12)
    np.testing.assert_allclose(p.evidence(h+4.,prob)[:,2],pure,atol=1.e-12)
    np.testing.assert_allclose(p.evidence(np.r_[np.zeros((1,9)),np.eye(9)*1000],prob)[:,2],0.,atol=1.e-12)
    np.testing.assert_allclose(p.evidence(h,p.moments(np.zeros((5,9,9)))),0.,atol=1.e-12)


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
        cached=p.cached_replay(tmp_path/'r69',cfg,model,qids)[0]
        np.testing.assert_allclose(s,cached,atol=1e-9)
        assert model.gate.params[f'mix_{n}'].shape==(2,5)
        np.testing.assert_allclose(s[:1],model.scores(q[:1],space=b.SPACE)[0],atol=1e-8)
        with pytest.raises(ValueError):
            p.cached_replay(tmp_path/'r69',cfg,model,qids[::-1])
        if start:
            np.testing.assert_array_equal(first,model.gate.params['pair_6'])
        first=model.gate.params['pair_6'].copy()
    assert methods({'verifier':'pair_interaction'})==(p.ARMS,p.PRIMARY)
    assert model.verify_one(q[1],space=p.SPACE)['margin']==pytest.approx(s[1,7])
    with np.load(path,allow_pickle=False) as data:
        content=dict(data)
    content['pair_8'][0,2,3]=-1.
    bad=tmp_path/'wrong.npz'
    np.savez(bad,**content)
    with pytest.raises(ValueError,match='pair probabilities'):
        p.Membership.load(bad)
