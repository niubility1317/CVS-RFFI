import numpy as np
import pytest

from experiments.osr import named_views as m,six_response as ref,band_span
from experiments.osr.score import methods


def test_claim_and_one_common_competitor_exclude_self_and_break_ties_symmetrically():
    rng=np.random.default_rng(962)
    z=rng.normal(size=(7,6,8))
    z[0,:,:3]=0.
    z[0,0,:3]=[2.,1.,0.]
    z[0,1,:3]=[0.,1.,2.]
    z[0,:,3:]=-1.
    mean,full=m.pairs(z)
    np.testing.assert_allclose(full[0,0,6:],z[0,:,1:3].mean(1))
    np.testing.assert_allclose(full[:,:,:6].mean(-1),mean[:,:,0])
    np.testing.assert_allclose(full[:,:,6:].mean(-1),mean[:,:,1],atol=1.e-10)
    p=rng.permutation(8)
    np.testing.assert_allclose(m.pairs(z[:,:,p])[1],full[:,p])
    with pytest.raises(ValueError):
        m.pairs(z[:,:2])


def test_shrinkage_stays_finite_for_redundant_views_and_repeated_episodes():
    rng=np.random.default_rng(963)
    a,b=(np.repeat(rng.normal(size=(n,2)),6,axis=1) for n in [150,30])
    fit=m.fit_views(a,b,6)
    assert 0.<fit[-1]<=1.
    np.testing.assert_allclose(fit,m.fit_views(np.tile(a,(5,1)),np.tile(b,(5,1)),6))
    z=np.zeros((6,12))
    np.testing.assert_array_equal(m.fit_views(z,z,6),np.r_[np.zeros(13),1.])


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
    target=tmp_path/'r96'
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
        fitted,_=m.proxy.calibration(model.gate.gram[:2])
        np.testing.assert_allclose(fitted,params[f'proxy_{n}'],atol=1.e-10)
        direct=m.proxy.all_claims(s[:,4],z[:,:2],m.proxy.rules(params,n))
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_views'))==(m.ARMS,m.PRIMARY)
