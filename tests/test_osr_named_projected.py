import numpy as np
import pytest

from experiments.osr import named_projected as m,named_link as ref,band_span
from experiments.osr.score import methods


def solve(x,q,k=4):
    gram=lambda a,b:np.repeat((a@b.T)[None],6,axis=0)
    model=m.Projected(gram(x,x),k)
    return model,model.scores(gram(q,x),np.repeat((q*q).sum(1)[None],6,axis=0))


def test_projected_variance_and_margins_match_explicit_features():
    rng=np.random.default_rng(121)
    x=rng.normal(size=(5,4,7))*np.arange(1,8)
    q=rng.normal(size=(13,7))
    model,z=solve(x.reshape(-1,7),q)
    centers=x.mean(1)
    delta=centers[:,None]-centers
    error=x-centers[:,None]
    proj=np.einsum('ncd,ijd->ncij',error,delta)
    var=(proj**2).sum((0,1))/15.
    np.testing.assert_allclose(model.projected,var,atol=1.e-10)
    sep=(delta**2).sum(2)
    d=((q[:,None]-centers)**2).sum(2)
    mid=(centers[:,None]+centers)/2.
    raw=((q[:,None,None]-mid)*delta).sum(3)
    t=raw*sep/(sep+d[:,:,None])
    v=t/np.sqrt(t*t+np.maximum(var,1.e-24))
    v[:,np.arange(5),np.arange(5)]=np.inf
    np.testing.assert_allclose(z[:,1],v.min(2),atol=1.e-10)
    np.testing.assert_array_equal(z[:,0]>=0,z[:,1]>=0)
    order=[2,0,4,1,3]
    np.testing.assert_allclose(solve(x[order,::-1].reshape(-1,7),q)[1],z[:,:,order],atol=1.e-10)


def test_pair_variation_is_directional_and_coincidence_is_neutral():
    centers=np.array([[0.,0.],[1.,0.],[0.,1.]])
    shifts=np.array([[0.,1.],[0.,-1.],[.1,0.],[-.1,0.]])
    x=(centers[:,None]+shifts).reshape(-1,2)
    model,s=solve(x,centers)
    assert model.unit[0,2]==pytest.approx(100.*model.unit[0,1])
    assert np.isfinite(s).all()
    np.testing.assert_allclose(solve(np.zeros((10,3)),np.zeros((1,3)),5)[1],0.)
    with pytest.raises(ValueError):
        solve(x[:-1],centers)


def test_packet_model_preserves_autonomous_and_named_controls(tmp_path):
    rng=np.random.default_rng(933)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=previous=None
    q=x[8]
    cfg=dict(branch_ref='r76',splits=['s6','s8'])
    ids=np.arange(len(q))
    target=tmp_path/'r121'
    out=target/'osr'
    out.mkdir(parents=True)
    head=tmp_path/'head/practical'
    head.mkdir(parents=True)
    cfg.update(classifier='R88',paths=['practical'],input_path='S0Q0',classifier_ref='head',stages=[6,8])
    (out/'complete.json').write_text('{"path":"osr"}',encoding='utf8')
    for start,n in [(0,6),(6,8)]:
        def enroll(module,prior):
            return module.Membership.register(list(map(str,range(start,n))),
                list(map(str,range(5*start,5*n))),x[start:n,:,:module.DEPTH],prior,params if not start else None,space=module.SPACE)
        model=enroll(m,model)
        previous=enroll(ref,previous)
        baseline,_,_,original=previous.gate.full(q[:,:ref.DEPTH])
        file=out/f'state-{n}.npz'
        model.save(file)
        model=m.Membership.load(file)
        s,h,w,z=model.gate.full(q)
        np.testing.assert_allclose(z[:,:6],original,atol=1.e-10)
        np.testing.assert_allclose(s,baseline,atol=1e-10)
        table=model.table(s,z)
        direct=previous.table(baseline,original)
        np.testing.assert_allclose(table[:,:,0],direct[:,:,2],atol=1.e-10)
        np.testing.assert_allclose(model.verify_all(q[0],space=m.SPACE),table[0],atol=1e-10)
        decision=model.verify_one(q[0],space=m.SPACE)
        assert decision['margin']==pytest.approx(s[0,7])
        with pytest.raises(ValueError):
            model.verify_claim(q[0],'absent',space=m.SPACE)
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_projected'))==(m.ARMS,m.PRIMARY)
