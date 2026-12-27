import numpy as np
import pytest

from experiments.osr import gallery_projection as p, branch_correlation as b
from experiments.osr.score import methods


def test_orthogonal_rays_and_pairwise_degeneracy():
    v=np.array([[.3,.4,0.],[-.3,-.4,0.],[.3,-.4,0.]])
    expected=np.array([[.16,.25,.09,.25],[0.,.25,0.,0.],[.09,.25,0.,.09]])/1.2
    np.testing.assert_allclose(p.projection(np.eye(3),v),expected,atol=1e-12)
    a=np.ones((4,4))
    c=p.projection(a,np.array([[.5]*4]))
    np.testing.assert_allclose(c[0,3],.25*4/4.2)
    assert c[0,3]==pytest.approx(c[0,1])


def test_deleted_gallery_is_independent_and_score_order_invariant():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(6,5,2,8))
    pos,neg=next(p.episodes(x))
    x[0,1:]+=1000.
    re_pos,re_neg=next(p.episodes(x))
    np.testing.assert_array_equal(pos,re_pos)
    np.testing.assert_array_equal(neg,re_neg)
    centers=x.mean(1)
    probe=x[:,0]
    g,k=p.coordinates(centers,probe)
    a=p.projection(g,k)
    g,k=p.coordinates(centers[::-1],probe)
    np.testing.assert_allclose(p.projection(g,k),a,atol=1e-12)
    assert (a[:,3]>=a[:,0]-1e-12).all()
    assert (a[:,1]>=a[:,3]-1e-12).all()


def test_cached_and_online_histories(tmp_path):
    rng=np.random.default_rng(61)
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
        cached=p.cached_replay(tmp_path/'r61',cfg,model,qids)[0]
        np.testing.assert_allclose(s,cached,atol=1e-9)
        gram,cross=p.coordinates(model.gate.centers[:,:,p.PA],b.unfold(q)[:,:,p.PA])
        np.testing.assert_allclose(cross,v[:,1],atol=1e-9)
        np.testing.assert_allclose(gram,model.gate.params[f'gram_{n}'],atol=1e-12)
        np.testing.assert_allclose(s[:1],model.scores(q[:1],space=b.SPACE)[0],atol=1e-8)
        with pytest.raises(ValueError):
            p.cached_replay(tmp_path/'r61',cfg,model,qids[::-1])
        if start:
            np.testing.assert_array_equal(first,model.gate.params['rule_6'])
        first=model.gate.params['rule_6'].copy()
    assert methods({'verifier':'gallery_projection'})==(p.ARMS,p.PRIMARY)
    assert model.verify_one(q[1],space=p.SPACE)['margin']==pytest.approx(s[1,7])
