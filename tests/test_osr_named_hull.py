import numpy as np
import pytest
from scipy.optimize import minimize

from experiments.osr import named_hull as m,named_link as ref,band_span
from experiments.osr.score import methods


@pytest.mark.parametrize('k',[4,5])
def test_hull_matches_direct_constrained_distance_and_respects_support_order(k):
    rng=np.random.default_rng(106)
    n=3
    bank=rng.normal(size=(6,n,k,7))*np.arange(1,7)[:,None,None,None]
    queries=rng.normal(size=(6,4,7))
    queries[:,0]=bank[:,0].mean(1)
    queries[:,1]=bank[:,0,0]*4.
    def distances(B):
        x=B.reshape(6,n*k,7)
        h=m.Hull(x@x.transpose(0,2,1),k)
        return h.distances(queries@x.transpose(0,2,1),(queries**2).sum(2))
    actual=distances(bank)
    np.testing.assert_allclose(actual,distances(bank[:,:,::-1]),atol=1.e-10)
    assert (actual[:,1]<=actual[:,0]).all() and abs(actual[0,1,0])<1.e-10
    assert actual[1,1,0]<actual[1,0,0]
    sc=bank.var(2,ddof=1).sum(2).mean(1)
    for b in range(len(queries[0])):
        for i in range(n):
            def cost(a):
                residual=queries[:,b]-a@bank[:,i]
                return np.mean((residual**2).sum(1)/sc)+np.sum((a-1./k)**2)/k
            start=np.ones(k)/k
            solution=minimize(cost,start,method='SLSQP',bounds=[(0.,1.)]*k,
                constraints={'type':'eq','fun':lambda a:a.sum()-1.},tol=1.e-11)
            assert solution.success
            assert actual[b,0,i]==pytest.approx(cost(start),abs=1.e-8)
            assert actual[b,1,i]==pytest.approx(solution.fun,abs=1.e-8)


def test_degenerate_support_and_wrong_feature_count():
    h=m.Hull(np.zeros((6,10,10)),5)
    assert np.all(h.scores(np.zeros((6,3,10)),np.zeros((6,3)))==1.)
    with pytest.raises(ValueError):
        m.Hull(np.zeros((6,11,11)),5)
    with pytest.raises(ValueError):
        m.observations(np.zeros((4,6,12)))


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
    target=tmp_path/'r106'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_hull'))==(m.ARMS,m.PRIMARY)
