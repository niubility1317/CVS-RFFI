import numpy as np
import pytest

from experiments.osr import named_nested as m,six_response as ref,band_span
from experiments.osr.score import methods


def test_nested_calibration_is_blind_to_every_outer_probe_and_the_whole_absent_device():
    rng=np.random.default_rng(1020)
    x=rng.normal(size=(6,30,28))
    ix=np.arange(30).reshape(6,5)
    train=ix[:,1:]
    def model(x):
        return m.inner_models(x@x.transpose(0,2,1),train)[2]
    old=model(x)
    x[:,ix[:,0]]=rng.normal(size=(6,6,28))*100.
    x[:,ix[2]]=rng.normal(size=(6,5,28))*100.
    np.testing.assert_allclose(model(x),old,atol=1.e-10)
    x[:,ix[3,1]]*=2.
    assert not np.allclose(model(x),old)


def test_shared_inner_fits_match_the_independently_rebuilt_outer_fold():
    rng=np.random.default_rng(1021)
    x=rng.normal(size=(6,30,36))
    K=x@x.transpose(0,2,1)
    train=np.arange(30).reshape(6,5)[:,1:]
    shared=m.inner_models(K,train)[0]
    inner=train[1:]
    pos,neg=[],[]
    for f in range(4):
        for j in range(5):
            keep=np.delete(np.arange(5),j)
            z=m.response(K,np.delete(inner[keep],f,axis=1),inner[:,f])
            pairs=m.views.pairs(z)[1]
            pos.append(pairs[keep,np.arange(4)])
            neg.append(pairs[j])
    expected=m.views.fit_views(np.concatenate(pos),np.concatenate(neg),5)
    np.testing.assert_allclose(shared,expected,atol=1.e-10)


def test_replay_reproduces_online_template_and_linked_comparison(tmp_path):
    rng=np.random.default_rng(933)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=previous=None
    q=x[8]
    cfg=dict(branch_ref='r87',splits=['s6','s8'])
    dst=tmp_path/'r87/osr'
    dst.mkdir(parents=True)
    ids=np.arange(len(q))
    target=tmp_path/'r102'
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
        np.testing.assert_allclose(s[:,:5],baseline[:,:5],atol=1e-10)
        np.testing.assert_allclose(s[:,7],baseline[:,5],atol=1e-10)
        table=model.table(s,z)
        params=model.gate.params
        direct=m.views.all_claims(s[:,4],z,m.views.rules(params,n))
        np.testing.assert_allclose(table[:,:,0],direct[:,:,2],atol=1.e-10)
        np.testing.assert_allclose(model.verify_all(q[0],space=m.SPACE),table[0],atol=1e-10)
        split=params[f'split_{n}']
        assert split[0,-1]==pytest.approx(params[f'count_{n}'][1]/params[f'count_{n}'][0])
        decision=model.verify_one(q[0],space=m.SPACE)
        assert decision['margin']==pytest.approx(s[0,7])
        with pytest.raises(ValueError):
            model.verify_claim(q[0],'absent',space=m.SPACE)
        with pytest.raises(ValueError):
            m.cached_replay(target,cfg,model,ids[::-1])
        np.savez(out/f'choices-{n}.npz',names=model.names,ids=ids,space=m.SPACE,arms=model.arms,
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_nested'))==(m.ARMS,m.PRIMARY)
