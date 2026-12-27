import numpy as np
import pytest

from experiments.osr import named_change as m,six_response as ref,band_span
from experiments.osr.score import methods


def test_prior_uses_matched_name_or_shared_tied_leaders():
    rng=np.random.default_rng(971)
    z=rng.normal(size=(3,6,9))
    old=np.zeros((3,6,6))
    old[:,0,1]=old[:,2,3]=1.
    d=m.change(z,old)
    np.testing.assert_allclose(d[:,:,:6],z[:,:,:6]-old)
    np.testing.assert_allclose(d[:,:,6:],z[:,:,6:]-old[:,:,[1,3]].mean(2,keepdims=True))
    np.testing.assert_array_equal(m.change(z,None),np.zeros_like(z))
    with pytest.raises(ValueError):
        m.change(z,z)


def test_schur_increment_equals_joint_log_ratio_at_r96_ridge():
    rng=np.random.default_rng(972)
    a,b=rng.normal(size=(90,18)),rng.normal(size=(30,18))+.5
    a[:,12:]+=a[:,:6]
    b[:,12:]+=b[:,:6]
    current=m.views.fit_views(a[:,:12],b[:,:12],6)
    add=m.fit(a,b,current[-1])
    S=.5*(np.cov(a.T,bias=True)+np.cov(b.T,bias=True))
    C=(1.-current[-1])*S+current[-1]*np.trace(S[:12,:12])/12.*np.eye(18)
    w=np.linalg.solve(C,a.mean(0)-b.mean(0))
    joint=np.r_[w,-.5*w@(a.mean(0)+b.mean(0))]
    np.testing.assert_allclose(joint,np.r_[current[:12],np.zeros(6),current[12]]+add[1],atol=1.e-10)
    np.testing.assert_array_equal(add[0,:12],np.zeros(12))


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
    target=tmp_path/'r97'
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
        direct=m.views.all_claims(s[:,4],z[:,:6],m.views.rules(params,n))
        np.testing.assert_allclose(table[:,:,0],direct[:,:,2],atol=1.e-10)
        if not start:
            np.testing.assert_array_equal(table[:,:,0],table[:,:,2])
        else:
            assert np.any(np.abs(table[:,:,0]-table[:,:,2])>.0001)
            np.testing.assert_allclose(z[:,6:,:start],z[:,:6,:start]-initial,atol=1.e-10)
        initial=z[:,:6]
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_change'))==(m.ARMS,m.PRIMARY)
