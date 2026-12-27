import json
import numpy as np
import pytest
from scipy.special import logsumexp

from experiments.osr import device_predictive as p, branch_correlation as b
from experiments.osr.score import methods


def test_removed_records_cannot_affect_population():
    rng=np.random.default_rng(701)
    x=rng.normal(size=(6,5,32,320))
    before=next(p.episodes(x))[2]
    x[0,1:]+=10.
    after=next(p.episodes(x))[2]
    np.testing.assert_array_equal(before[1],after[1])
    assert np.max(abs(before[0]-after[0]))>.01
    x[0,0]+=1.
    final=next(p.episodes(x))[2]
    np.testing.assert_array_equal(after[:,1:],final[:,1:])
    with pytest.raises(ValueError):
        next(p.episodes(x[:,:4]))


def test_marginal_matches_direct_log_density_and_degenerate_views():
    rng=np.random.default_rng(702)
    x=rng.normal(size=(6,5,32,320))
    x+=rng.normal(size=(6,1,32,320))
    q=rng.normal(size=(3,32,320))
    gallery=p.Gallery(x)
    j=8
    d=int(p.D[j])
    m=x[:,:,j].mean(1)
    origin=m.mean(0)
    w=x[:,:,j].var(axis=1,ddof=1).mean(0).mean()
    bb=max(0.,m.var(0,ddof=1).mean()-w/5)
    predictive=w+1./(1./bb+5./w)
    mean=origin+(m-origin)*(bb/(bb+w/5))
    pos=-.5*(d*np.log(predictive)+np.square(q[:,None,j]-mean).sum(2)/predictive)
    bg=-.5*(d*np.log(w+bb)+np.square(q[:,j]-origin).sum(1)/(w+bb))
    np.testing.assert_allclose(gallery(q)[:,j],(logsumexp(pos,axis=1)-np.log(6)-bg)/d,atol=1.e-10)
    np.testing.assert_allclose(p.Gallery(x+2.)(q+2.),gallery(q),atol=1.e-10)
    z=p.Gallery(np.zeros_like(x))(np.zeros_like(q))
    np.testing.assert_allclose(z,0.,atol=1.e-12)
    np.testing.assert_allclose(p.increments(z,np.zeros((2,2,32))),0.,atol=1.e-12)
    with pytest.raises(ValueError):
        p.increments(z[:,:17],np.zeros((2,2,32)))


@pytest.mark.parametrize('version',['spherical','moderated'])
def test_cached_and_online_histories(tmp_path,version):
    from experiments.osr.device_predictive import resolve
    p=resolve(dict(predictive_model=version))
    rng=np.random.default_rng(64)
    x=rng.normal(size=(9,5,p.DEPTH,320)).astype('f')*.02
    for j,width in b.w.VIEWS:
        x[:,:,j,width:]=0.
    names=tuple('abcdefghi')
    ids=tuple(map(str,range(45)))
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=reference=None
    cfg=dict(branch_ref='r59',splits=['s6','s8'],mirror_ref='r45',seed=1,parent='test')
    folder=tmp_path/'r59/osr'
    folder.mkdir(parents=True)
    qids=np.arange(5)
    q=x[8]
    parent=tmp_path/'r45'
    (parent/'prediction-input').mkdir(parents=True)
    (parent/'osr').mkdir()
    space='pamf-f0-2701-r69-stf-mirror-v1'
    meta=dict(parent='test',model_seed=1,module=space,truth_read=False,query_fit=False)
    file=parent/'osr/complete.json'
    file.write_text(json.dumps(meta),encoding='utf8')
    np.savez(parent/'prediction-input/query.npz',ids=qids,x=q[:,:57],space=space,role='query')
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
        cached=p.cached_replay(tmp_path/'r70',cfg,model,qids)[0]
        np.testing.assert_allclose(s,cached,atol=1e-9)
        assert model.gate.params[f'mix_{n}'].shape==(2,5)
        np.testing.assert_allclose(s[:1],model.scores(q[:1],space=b.SPACE)[0],atol=1e-8)
        with pytest.raises(ValueError):
            p.cached_replay(tmp_path/'r70',cfg,model,qids[::-1])
        if start:
            np.testing.assert_array_equal(first,model.gate.params['cal_6'])
        first=model.gate.params['cal_6'].copy()
    assert methods({'verifier':'device_predictive','predictive_model':version})==(p.ARMS,p.PRIMARY)
    assert model.verify_one(q[1],space=p.SPACE)['margin']==pytest.approx(s[1,7])
    file.write_text(json.dumps(dict(meta,query_fit=True)),encoding='utf8')
    with pytest.raises(ValueError,match='blind prefix'):
        p.cached_replay(tmp_path/'r70',cfg,model,qids)
