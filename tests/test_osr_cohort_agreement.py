import itertools

import numpy as np
import pytest

from experiments.osr import cohort_agreement as p, branch_correlation as b, identity_mixture as old
from experiments.osr.score import methods


def test_agreement_tracks_permutation_average_even_with_ties():
    h=np.array([[.3,2.,-1.,2.],[3.,0.,-1.,2.]])
    ell=np.array([[2.,.7,.6,-.4],[.1,-.5,.3,-1.]])
    total,level,align,tail=p.decompose(h,ell)
    def oracle(a,z):
        weights=np.exp(a)/np.exp(a).sum()
        baseline=np.mean([weights@np.exp(v) for v in itertools.permutations(z)])
        return np.log(baseline),np.log((weights@np.exp(z))/baseline)
    for i,(a,z) in enumerate(zip(h,ell)):
        ref=oracle(a,z)
        assert level[i]==pytest.approx(ref[0])
        assert align[i]==pytest.approx(ref[1])
        assert tail[i]==pytest.approx(np.mean([oracle(np.delete(a,j),np.delete(z,j))[1]
                                              for j in np.flatnonzero(a==max(a))]))
    shift=p.decompose(h+2,ell+3)
    np.testing.assert_allclose(shift[0],total+3)
    np.testing.assert_allclose(shift[2:],(align,tail))
    np.testing.assert_allclose(p.decompose(h[:,::-1],ell[:,::-1]),(total,level,align,tail))


def test_peak_removal_is_local_and_preserves_original_control():
    rng=np.random.default_rng(6502)
    h,w=rng.normal(size=(2,17,11))
    rule=old.calibration(rng.normal(size=(5,11,11,2)))
    v=p.increments(h,w,rule)
    np.testing.assert_allclose(v[:,0],old.increments(h,w,rule)[:,3])
    np.testing.assert_allclose(v[:,0],v[:,1]+v[:,2],atol=1e-12)
    j=h.argmax(1)
    h[np.arange(len(h)),j]+=2000
    w[np.arange(len(h)),j]-=900
    u=p.increments(h,w,rule)
    np.testing.assert_allclose(v[:,3]-v[:,0],u[:,3]-u[:,0],atol=1e-10)
    np.testing.assert_allclose(p.increments(h,w,rule*0),0.,atol=1e-12)
    with pytest.raises(ValueError):
        p.decompose(h,w[:,:4])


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
        cached=p.cached_replay(tmp_path/'r65',cfg,model,qids)[0]
        np.testing.assert_allclose(s,cached,atol=1e-9)
        assert model.gate.params[f'mix_{n}'].shape==(2,5)
        np.testing.assert_allclose(s[:1],model.scores(q[:1],space=b.SPACE)[0],atol=1e-8)
        with pytest.raises(ValueError):
            p.cached_replay(tmp_path/'r65',cfg,model,qids[::-1])
        if start:
            np.testing.assert_array_equal(first,model.gate.params['mix_6'])
        first=model.gate.params['mix_6'].copy()
    assert methods({'verifier':'cohort_agreement'})==(p.ARMS,p.PRIMARY)
    assert model.verify_one(q[1],space=p.SPACE)['margin']==pytest.approx(s[1,7])
