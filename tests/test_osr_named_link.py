import numpy as np
import pytest

from experiments.osr import named_link as m,six_response as ref,band_span
from experiments.osr.score import methods


def test_links_have_equal_local_slope_and_can_cross_both_fixed_offset_limits():
    raw=np.array([-8.,-2.,-1.e-6,0.,1.e-6,2.,8.])
    z=np.zeros((len(raw),6,6))
    z[:,0,0]=raw/10.
    w=np.zeros(14)
    w[0]=20.
    x=m.all_claims(np.zeros(len(raw)),z,w)[:,0]
    np.testing.assert_allclose(x[:,2],raw)
    np.testing.assert_allclose(x[2:5],np.broadcast_to(raw[2:5,None],(3,3)),atol=1.e-15)
    assert (np.diff(abs(x),axis=1)>=-1.e-14).all()
    y=m.all_claims(-np.sign(raw)*1.3,z,w)[:,0]
    assert y[0,0]>0 and y[-1,0]<0
    assert (y[0,1:]<0).all() and (y[-1,1:]>0).all()
    with pytest.raises(ValueError):
        m.all_claims(np.zeros(len(raw)),z[:,:2],w)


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
    target=tmp_path/'r99'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_link'))==(m.ARMS,m.PRIMARY)
