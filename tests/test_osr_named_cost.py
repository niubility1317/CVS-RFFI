import numpy as np
import pytest

from experiments.osr import named_cost as m,partial_identity as ref,band_span
from experiments.osr.score import methods


def test_cost_is_exact_expected_budget_and_centered_term_removes_prior_shift():
    p=np.array([[.1,.3],[.7,.2],[.2,.2]])
    result=m.costs(np.log(p),.5)
    raw=6.*p[:,0]+p[:,1]
    np.testing.assert_allclose(np.exp(result[:,1]),raw)
    np.testing.assert_allclose(np.exp(result[:,2]),raw/3.5)
    assert result[0,2]<result[0,0]
    assert result[1,2]>result[1,0]
    assert result[2,2]==pytest.approx(result[2,0])
    for rate in (0.,1.):
        x=np.full((3,2),-np.inf)
        x[:,int(rate==0.)]=[.1,2.,-2.]
        out=m.costs(x,rate)
        np.testing.assert_allclose(out[:,0],out[:,2])


def test_baseline_is_unchanged_and_cost_only_cannot_close_acceptances():
    rng=np.random.default_rng(932)
    v=rng.normal(size=(13,2,6))
    rule=(rng.normal(size=(2,3)),rng.normal(size=(2,3)))
    profile=np.column_stack((rng.normal(size=(2,3)),[.7,.3]))
    s=rng.normal(size=13)
    x=m.all_claims(s,v,(rule,profile))
    np.testing.assert_allclose(x[:,:,0],m.mix.all_claims(s,v,(rule,profile))[:,:,2])
    assert (x[:,:,1]>=x[:,:,0]-1.e-12).all()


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
    target=tmp_path/'r93'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_cost'))==(m.ARMS,m.PRIMARY)
