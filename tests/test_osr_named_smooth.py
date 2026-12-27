import numpy as np
import pytest

from experiments.osr import named_smooth as m,six_response as ref,band_span,named_link
from experiments.osr.score import methods



def test_unit_bandwidth_matches_linear_and_duplicate_samples_have_no_extra_mass():
    rng=np.random.default_rng(107)
    a,b,x=[rng.normal(size=(n,12)) for n in (132,15,275)]
    pars=m.fit_kernels(a,b,9)
    linear=m.views.fit_views(a,b,9)
    result=m.log_mixtures(x,pars,1.)
    expected=x@linear[:12]+linear[12]
    np.testing.assert_allclose(result,np.column_stack((expected,expected)),atol=1.e-10)
    more=(*pars[:2],np.tile(pars[2],(3,1)),pars[3])
    np.testing.assert_allclose(m.log_mixtures(x,more,.8),m.log_mixtures(x,pars,.8),atol=1.e-10)
    np.testing.assert_allclose(m.log_mixtures(x[:1],pars,.8),m.log_mixtures(x,pars,.8)[:1],atol=1.e-10)


def test_different_shapes_with_equal_means_and_nonfinite_probe():
    x=np.eye(12)
    large=np.stack((x[0],-x[0]))
    small=np.stack((x[1],-x[1]))
    params=(np.eye(12),np.zeros((2,12)),large,small)
    out=m.log_mixtures(x[:2],params,.5)
    np.testing.assert_allclose(out[:,0],0.,atol=1.e-10)
    assert out[0,1]>0. and out[1,1]==pytest.approx(-out[0,1])
    with pytest.raises(ValueError):
        m.log_mixtures(x*np.nan,params,.5)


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
    target=tmp_path/'r107'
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
        direct=named_link.all_claims(s[:,4],z,named_link.rules(params,n))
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_smooth'))==(m.ARMS,m.PRIMARY)
