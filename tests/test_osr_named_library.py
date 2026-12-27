import numpy as np
import pytest
from scipy.optimize import minimize

from experiments.osr import named_library as m,named_link as ref,band_span
from experiments.osr.score import methods


@pytest.mark.parametrize("k",[4,5])
def test_complete_simplex_fit_matches_independent_solver(k):
    rng=np.random.default_rng(111+k)
    n=7
    v=rng.normal(size=(7,n*k+4,19))
    v=v/np.linalg.norm(v,axis=2,keepdims=True)
    g=v@v.transpose(0,2,1)
    h=m.Library(g[:,:-4,:-4],k)
    cross=g[:,-4:,:-4]
    diag,products=h.coordinates(cross)
    sq,d,x,gap=h.distances(cross)
    assert (x>=0.).all() and (d<=sq.min(1)+1.e-10).all()
    np.testing.assert_allclose(x.sum(1),1.,atol=1.e-10)
    np.testing.assert_allclose(h.fields(cross[:,:1]),h.fields(cross)[:1],atol=1.e-10)
    for j in range(4):
        def cost(a):
            return diag[j]+a@h.centers@a-2*a@products[j]
        result=minimize(cost,np.ones(n)/n,method='SLSQP',bounds=[(0.,1.)]*n,
            constraints={'type':'eq','fun':lambda a:a.sum()-1},tol=1.e-12)
        assert result.success
        assert d[j]-gap[j]-1.e-10<=result.fun<=d[j]+1.e-8
        assert abs(d[j]-result.fun)<1.e-7
    with pytest.raises(ValueError):
        h.distances(cross[:,:,:-1])


def test_empty_variation_and_simplex_projection():
    with pytest.raises(ValueError):
        m.Library(np.ones((7,15,15)),5)
    np.testing.assert_allclose(m.simplex(np.array([[-2.,1.,3.],[.8,.4,-1.]])),[[0.,0.,1.],[.7,.3,0.]],atol=1.e-10)
    with pytest.raises(ValueError):
        m.observations(np.ones((2,8,6)))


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
    target=tmp_path/'r111'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_library'))==(m.ARMS,m.PRIMARY)
