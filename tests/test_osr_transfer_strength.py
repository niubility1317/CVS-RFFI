import numpy as np
import pytest

from experiments.osr import transfer_strength as p, branch_correlation as b, identity_mixture as old
from experiments.osr.score import methods


def test_pa_matches_previous_and_complementary_directions():
    rng=np.random.default_rng(6401)
    x=rng.normal(size=(5,9,9,4))
    x+=np.eye(9)[None,:,:,None]*np.array([1.,.4,.7,-.2])
    full,fit=p.directions(x)
    original=old.calibration(x[:,:,:,[0,2]])
    h,w=rng.normal(size=(2,12,9))
    witness=np.stack((w*0,w,w*0),axis=1)
    check=p.increments(h,witness,full[:1])[:,0]
    np.testing.assert_allclose(check,old.increments(h,w,original)[:,3],atol=1e-10)
    rule,summary,held=p.calibration(x)
    np.testing.assert_allclose(rule[1],full[1])
    np.testing.assert_allclose(summary[1],held.mean(0))
    assert np.all(summary[2]>=0) and np.all(summary[2]<=fit)
    assert fit[1]>=fit[0]-1e-10
    # A new feature exactly spanned by existing features must not inflate evidence.
    repeated=x.copy()
    repeated[...,1]=2*x[...,2]+x[...,0]
    repeated[...,3]=x[...,2]-3*x[...,0]
    joint,fit=p.directions(repeated)
    np.testing.assert_allclose(fit[0],fit[1],atol=1e-10)
    np.testing.assert_allclose(repeated@joint[0,:4]+joint[0,4],repeated@joint[1,:4]+joint[1,4],atol=1e-10)


def test_pair_deletion_and_permutation():
    rng=np.random.default_rng(6402)
    x=rng.normal(size=(5,7,7,4))
    seq=rng.permutation(7)
    a,u,h=p.calibration(x)
    z,v,g=p.calibration(x[:,seq][:,:,seq])
    np.testing.assert_allclose(a,z,atol=1e-10)
    np.testing.assert_allclose(h[seq],g,atol=1e-10)
    x[:,:,3]+=900.
    x[:,3,3]-=900.
    assert p.calibration(x)[2][3,1]==pytest.approx(h[3,1])
    assert np.all(p.calibration(np.zeros_like(x))[0]==0.)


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
        cached=p.cached_replay(tmp_path/'r64',cfg,model,qids)[0]
        np.testing.assert_allclose(s,cached,atol=1e-9)
        assert model.gate.params[f'coef_{n}'].shape==(4,5)
        np.testing.assert_allclose(s[:1],model.scores(q[:1],space=b.SPACE)[0],atol=1e-8)
        with pytest.raises(ValueError):
            p.cached_replay(tmp_path/'r64',cfg,model,qids[::-1])
        if start:
            np.testing.assert_array_equal(first,model.gate.params['coef_6'])
        first=model.gate.params['coef_6'].copy()
    assert methods({'verifier':'transfer_strength'})==(p.ARMS,p.PRIMARY)
    assert model.verify_one(q[1],space=p.SPACE)['margin']==pytest.approx(s[1,7])
