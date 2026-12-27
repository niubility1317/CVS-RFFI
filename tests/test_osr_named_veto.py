import numpy as np
import pytest

from experiments.osr import named_veto as m,six_response as ref,band_span,named_link
from experiments.osr.score import methods



def test_historical_disagreement_cannot_veto_but_two_negatives_can():
    base=np.array([-.8,.2,-.8,0.])
    lift=np.array([.2,-.8,-.3,-.1])
    claim=np.repeat((base+lift)[:,None],6,axis=1)
    state=np.zeros((4,2,8))
    m.update(state,0,base,claim)
    np.testing.assert_allclose(state[:,1,0],2.*np.maximum(base,lift),atol=1.e-12)
    z=np.zeros((4,8,8))
    z[:,6:]=state
    t=m.all_claims(np.ones(4),z,(np.zeros(14),6))
    assert (t[:,:6,1]<0).all()
    np.testing.assert_array_equal(t[:,0,2]>=0,[True,True,False,True])
    np.testing.assert_allclose(t[:,6:],1.)
    with pytest.raises(ValueError):
        m.all_claims(np.ones(4),z,(np.zeros(14),9))


def test_replay_reproduces_online_template_and_linked_comparison(tmp_path):
    rng=np.random.default_rng(933)
    x=rng.normal(size=(11,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=previous=None
    q=x[10]
    cfg=dict(branch_ref='r87',splits=['s6','s8','s10'])
    dst=tmp_path/'r87/osr'
    dst.mkdir(parents=True)
    ids=np.arange(len(q))
    target=tmp_path/'r109'
    out=target/'osr'
    out.mkdir(parents=True)
    head=tmp_path/'head/practical'
    head.mkdir(parents=True)
    cfg.update(classifier='R88',paths=['practical'],input_path='S0Q0',classifier_ref='head',stages=[6,8,10])
    (out/'complete.json').write_text('{"path":"osr"}',encoding='utf8')
    for start,n in [(0,6),(6,8),(8,10)]:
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
        direct=named_link.all_claims(s[:,4],z[:,:6],named_link.rules(params,n))
        np.testing.assert_allclose(table[:,:,0],direct[:,:,2],atol=1.e-10)
        if start:
            np.testing.assert_allclose(table[:,:start,1],np.minimum(prev[:,:,1],table[:,:start,0]),atol=1.e-10)
            np.testing.assert_allclose(table[:,:start,2],np.minimum(veto,table[:,:start,0]),atol=1.e-10)
        assert (table[:,:,1]<=table[:,:,2]).all() and (table[:,:,2]<=table[:,:,0]).all()
        next_veto=2.*np.maximum(s[:,4,None],table[:,:,0]-s[:,4,None])
        if start:
            next_veto[:,:start]=np.minimum(next_veto[:,:start],veto)
        veto=next_veto
        np.testing.assert_array_equal(table[:,start:,0],table[:,start:,2])
        prev=table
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
    with np.load(out/'pred-10.npz') as g:
        m.verify_bound(out,10,g,ids)
        for name in model.names:
            assert model.attach(decision,name)['accepted']==decision['accepted']
        for i in range(len(ids)):
            v=model.verify_claim(q[i],model.names[i],space=m.SPACE)
            assert v['margin']==pytest.approx(g['score'][i,7])
        np.testing.assert_allclose(g['score'][:,5:8],table[ids,ids])
        with pytest.raises(ValueError):
            m.verify_bound(out,10,g,ids[::-1])
    assert methods(dict(verifier='device_predictive',predictive_model='named_veto'))==(m.ARMS,m.PRIMARY)
