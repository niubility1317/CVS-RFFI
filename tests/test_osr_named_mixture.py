import numpy as np
import pytest

from experiments.osr import named_mixture as m,partial_identity as ref,band_span
from experiments.osr.score import methods


def test_logsumexp_matches_full_density_ratio():
    rng=np.random.default_rng(921)
    a=rng.normal(size=(50,2))
    b=rng.normal(size=(15,2))
    h=np.arange(50)<28
    rule=m.components(a,b,h,6)
    x=rng.normal(size=(12,2))
    C=m.proxy.common_covariance(a,b,6)
    def density(mu):
        diff=x-mu
        return np.exp(-.5*(diff*np.linalg.solve(C,diff.T).T).sum(1))
    expected=(.56*density(a[h].mean(0))+.44*density(a[~h].mean(0)))/density(b.mean(0))
    np.testing.assert_allclose(np.logaddexp.reduce(m.log_components(x,rule),axis=1),np.log(expected),atol=1e-12)


def test_single_observed_group_reduces_to_pooled_known():
    rng=np.random.default_rng(922)
    a=rng.normal(size=(60,2))
    b=rng.normal(size=(16,2))
    x=rng.normal(size=(4,6,2))
    pooled=m.proxy.fit(a,b,6)[1]
    for value in (True,False):
        rule=m.components(a,b,np.full(len(a),value),6)
        result=np.logaddexp.reduce(m.log_components(x,rule),axis=2)
        np.testing.assert_allclose(result,x@pooled[:2]+pooled[2],atol=1.e-12)
    with pytest.raises(ValueError):
        m.log_components(x,np.zeros((2,4)))


def test_replay_reproduces_online_template_and_linked_comparison(tmp_path):
    rng=np.random.default_rng(924)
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
    target=tmp_path/'r92'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_mixture'))==(m.ARMS,m.PRIMARY)
