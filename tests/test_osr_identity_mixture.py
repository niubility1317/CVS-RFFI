import numpy as np
import pytest

from experiments.osr import identity_mixture as p, branch_correlation as b
from experiments.osr.score import methods


def test_duplicate_signal_is_removed_conditionally():
    rng=np.random.default_rng(622)
    h=rng.normal(size=(5,8,8))+np.eye(8)
    w=2*h-3
    rule=p.calibration(np.stack([h,w],-1))
    assert rule[1,0]==pytest.approx(2.)
    delta=p.increments(h[0],w[0],rule)
    np.testing.assert_array_equal(delta[:,2:],0.)
    assert (np.abs(delta[:,:2])>0).any()
    with pytest.raises(ValueError):
        p.calibration(np.full((5,6,6,2),np.nan))


def test_mixture_is_order_independent_and_keeps_non_winners():
    rule=np.array([[0.,1.,-1.,1.,2.],[.1,1.,-1.,1.,2.]])
    h=np.array([[1.,0.,-.5],[1e3,.1,-1e3]])
    w=np.array([[-.3,.7,.1],[0.,.1,-1.]])
    got=p.increments(h,w,rule)
    assert np.isfinite(got).all() and got[0,1]>got[0,0]
    for i,beta in enumerate((0.,.1)):
        a=np.exp(h[0])
        v=np.exp(2*(w[0]-beta*h[0]))
        assert got[0,2*i+1]==pytest.approx(np.log(a@v/a.sum()))
    np.testing.assert_allclose(p.increments(h[:,::-1],w[:,::-1],rule),got,atol=1e-10)


def test_cached_and_online_histories(tmp_path):
    rng=np.random.default_rng(62)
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
        cached=p.cached_replay(tmp_path/'r62',cfg,model,qids)[0]
        np.testing.assert_allclose(s,cached,atol=1e-9)
        assert model.gate.params[f'mix_{n}'].shape==(2,5)
        np.testing.assert_allclose(s[:1],model.scores(q[:1],space=b.SPACE)[0],atol=1e-8)
        with pytest.raises(ValueError):
            p.cached_replay(tmp_path/'r62',cfg,model,qids[::-1])
        if start:
            np.testing.assert_array_equal(first,model.gate.params['mix_6'])
        first=model.gate.params['mix_6'].copy()
    assert methods({'verifier':'identity_mixture'})==(p.ARMS,p.PRIMARY)
    assert model.verify_one(q[1],space=p.SPACE)['margin']==pytest.approx(s[1,7])
