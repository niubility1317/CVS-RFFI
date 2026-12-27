import numpy as np
import pytest

from experiments.osr import named_proxy as m,partial_identity as ref,band_span
from experiments.osr.score import methods


def test_runner_up_never_counts_the_claim_and_preserves_ties():
    v=np.array([[.9,.7,.6],[.5,.4,.5],[-.5,.1,-.9]])
    expected=np.column_stack([np.delete(v,i,axis=1).max(1) for i in range(v.shape[1])])
    np.testing.assert_allclose(m.rivals(v),expected)
    with pytest.raises(ValueError):
        m.rivals(v[:,:1])


def test_omitted_device_has_no_effect_on_accepted_device_training_episodes():
    rng=np.random.default_rng(911)
    x=rng.normal(size=(2,25,12))
    modified=x.copy()
    modified[:,:5]+=100.
    a,b,c=next(m.episodes(x@x.transpose(0,2,1)))
    d,e,f=next(m.episodes(modified@modified.transpose(0,2,1)))
    np.testing.assert_allclose(a,d,atol=1.e-9)
    np.testing.assert_array_equal(c,f)
    assert not np.allclose(b,e)
    rule,count=m.calibration(x@x.transpose(0,2,1))
    assert count[0]==100 and count[2]==25 and rule[0,1]==0.


def test_common_covariance_linear_ratio_and_candidate_independence():
    a=np.array([[.1,.2],[.2,.1],[.1,.3]])
    b=np.array([[-.2,.2],[-.2,.4],[.1,.1]])
    w=m.fit(a,b,5)
    assert np.all(w[:,:2]@a.mean(0)+w[:,2]>0.)
    assert np.all(w[:,:2]@b.mean(0)+w[:,2]<0.)
    z=np.array([[[.1,.2,.5],[.1,.2,.6]]])
    r=np.array([[0.,0.,0.],[1.,1.,1.]])
    first=m.all_claims(np.zeros(1),z,(r,w))
    z[:,:,2]+=.1
    second=m.all_claims(np.zeros(1),z,(r,w))
    np.testing.assert_array_equal(first[0,0,:2],second[0,0,:2])
    assert first[0,0,2]!=second[0,0,2]


def test_replay_reproduces_online_template_and_linked_comparison(tmp_path):
    rng=np.random.default_rng(914)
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
    target=tmp_path/'r91'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_proxy'))==(m.ARMS,m.PRIMARY)
