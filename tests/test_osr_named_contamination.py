import numpy as np
import pytest
from experiments.osr import named_contamination as m,named_quality as ref,band_span,named_link
from experiments.osr.score import methods


def test_mixture_models_endpoint_contamination_and_extreme_values():
    odds=np.array([[-2500.,-4.,0.,4.,2500.]])
    r=np.array([[1.],[.6],[0.]])
    out=m.mixture(odds,r)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[0],odds[0],atol=1.e-12)
    np.testing.assert_array_equal(out[2],0.)
    np.testing.assert_allclose(out,-out[:,::-1],atol=1.e-12)
    p=np.exp(odds[:,1:4])
    np.testing.assert_allclose(out[1:2,1:4],np.log((.8*p+.2)/(.2*p+.8)))
    assert np.all(abs(out)<=r*abs(odds)+1.e-10)
    np.testing.assert_allclose(m.fraction(np.log(np.array([1.e-8,3./7+1.e-8,6./7+1.e-8]))),[1.,.5,0.],atol=1.e-10)


def test_uncertain_claim_recovers_global_score():
    rng=np.random.default_rng(115)
    z=rng.normal(size=(3,7,6))
    z[:,6,:]=0.
    base=rng.normal(size=3)
    out=m.all_claims(base,z,rng.normal(size=14))
    np.testing.assert_allclose(out[:,:,2],np.broadcast_to(base[:,None],(3,6)))
    z[1,6,2]-=1
    with pytest.raises(ValueError):
        m.all_claims(base,z,rng.normal(size=14))


def test_replay_reproduces_online_template_and_linked_comparison(tmp_path):
    rng=np.random.default_rng(933)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=previous=None
    q=x[8]
    cfg=dict(branch_ref='r114',splits=['s6','s8'])
    dst=tmp_path/'r114/osr'
    dst.mkdir(parents=True)
    ids=np.arange(len(q))
    target=tmp_path/'r115'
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
        np.testing.assert_allclose(s[:,7],baseline[:,7],atol=1e-10)
        table=model.table(s,z)
        params=model.gate.params
        direct=named_link.all_claims(s[:,4],z[:,:6],named_link.rules(params,n))
        np.testing.assert_allclose(table[:,:,0],direct[:,:,2],atol=1.e-10)
        np.testing.assert_allclose(model.verify_all(q[0],space=m.SPACE),table[0],atol=1e-10)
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_contamination'))==(m.ARMS,m.PRIMARY)
