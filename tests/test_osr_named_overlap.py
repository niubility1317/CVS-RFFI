import numpy as np
import pytest

from experiments.osr import named_overlap as m,partial_identity as ref,band_span
from experiments.osr.score import methods


@pytest.mark.parametrize('k',[4,5])
def test_partial_inversion_matches_direct_probe_geometry_and_noise(k):
    rng=np.random.default_rng(940+k)
    x=rng.normal(size=(2,7*k+11,40))
    gram=x@x.transpose(0,2,1)
    K,cross,diag=gram[:,:7*k,:7*k],gram[:,7*k:,:7*k],gram.diagonal(axis1=1,axis2=2)[:,7*k:]
    models=m.band.fit(K,k)
    shapes=m.geometry(models,K,k)
    z=ref.responses(models,cross,diag)
    for h,model in enumerate(models):
        u,total=model.coordinates(cross[h],diag[h])
        norm=np.diag(shapes[h,2])
        np.testing.assert_allclose(m.mean_match(z[:,h],shapes[h]),u/np.sqrt(total[:,None])/norm,atol=1.e-10)
        sq=model.normal.diagonal()
        np.testing.assert_allclose((norm**2).mean(),sq.mean())
    feat=m.features(z,shapes)
    assert np.isfinite(feat).all()
    order=rng.permutation(7)
    permuted=m.features(z[:,:,order],shapes[:,:,order][:,:,:,order])
    np.testing.assert_allclose(permuted,feat[:,order],atol=1.e-10)
    z[0,0,0]=1.
    with pytest.raises(ValueError):
        m.features(z,shapes)


def test_rival_projection_removes_shared_response_and_excludes_self():
    corr=np.array([[1.,.6],[.6,1.]])
    normal=np.eye(2)
    shape=np.stack([normal,normal,normal,corr])
    # With identity precision, this inverts to [0.5,0.3] exactly.
    t=np.array([.5,.3])
    z=t/np.sqrt(1.-t@t+t*t)
    f=m.features(np.tile(z,(1,2,1)),np.stack([shape,shape]))
    np.testing.assert_allclose(f[0,0],[.5,.3,0.],atol=1.e-12)
    np.testing.assert_allclose(f[0,1],[.3,.5,.4],atol=1.e-12)


def test_replay_reproduces_online_template_and_linked_comparison(tmp_path):
    rng=np.random.default_rng(933)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=previous=None
    q=x[8]
    cfg=dict(branch_ref='r76',splits=['s6','s8'])
    dst=tmp_path/'r76/osr'
    dst.mkdir(parents=True)
    ids=np.arange(len(q))
    target=tmp_path/'r94'
    out=target/'osr'
    out.mkdir(parents=True)
    head=tmp_path/'head/practical'
    head.mkdir(parents=True)
    cfg.update(classifier='R88',paths=['practical'],input_path='S0Q0',classifier_ref='head',stages=[6,8])
    (out/'complete.json').write_text('{"path":"osr"}',encoding='utf8')
    for start,n in [(0,6),(6,8)]:
        def enroll(module,prior):
            return module.Membership.register(list(map(str,range(start,n))),
                list(map(str,range(5*start,5*n))),x[start:n],prior,params if not start else None,space=m.SPACE)
        model=enroll(m,model)
        previous=enroll(ref,previous)
        baseline,h,w,z=previous.gate.full(q)
        np.savez(dst/f'pred-{n}.npz',names=previous.names,ids=ids,space=ref.SPACE,arms=ref.ARMS,
                 split=f's{n}',evidence=h,witness=w,predictive=z)
        file=out/f'state-{n}.npz'
        model.save(file)
        model=m.Membership.load(file)
        s,h,w,z=m.cached_replay(target,cfg,model,ids)
        np.testing.assert_allclose(s,baseline,atol=1e-10)
        table=model.table(s,z)
        params=model.gate.params
        direct=m.proxy.all_claims(s[:,4],z,m.proxy.rules(params,n))
        np.testing.assert_allclose(table[:,:,0],direct[:,:,2],atol=1.e-10)
        np.testing.assert_allclose(model.verify_all(q[0],space=m.SPACE),table[0],atol=1e-10)
        decision=model.verify_one(q[0],space=m.SPACE)
        assert decision['margin']==pytest.approx(s[0,7])
        with pytest.raises(ValueError):
            model.verify_claim(q[0],'absent',space=m.SPACE)
        with pytest.raises(ValueError):
            m.cached_replay(target,cfg,model,ids[::-1])
        np.savez(out/f'choices-{n}.npz',names=model.names,ids=ids,space=m.SPACE,arms=ref.ARMS,
                 split=f's{n}',evidence=h,witness=w,predictive=z,score=s,claims=table)
        np.savez(head/f'pred-{n}.npz',names=model.names,ids=ids,arm='neighbor',split=f's{n}',y=ids)
    m.bind_run(target,cfg)
    with np.load(out/'pred-8.npz') as g:
        m.verify_bound(out,8,g,ids)
        for name in model.names:
            assert model.attach(decision,name)['accepted']==decision['accepted']
        for i in range(len(ids)):
            v=model.verify_claim(q[i],model.names[i],space=m.SPACE)
            assert v['margin']==pytest.approx(g['score'][i,7])
        np.testing.assert_allclose(g['score'][:,5:8],table[ids,ids])
        with pytest.raises(ValueError):
            m.verify_bound(out,8,g,ids[::-1])
    assert methods(dict(verifier='device_predictive',predictive_model='named_overlap'))==(m.ARMS,m.PRIMARY)
