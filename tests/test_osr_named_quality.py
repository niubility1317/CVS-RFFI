import numpy as np
import pytest
from experiments.osr import named_quality as m,named_link as ref,band_span
from experiments.osr.score import methods


def test_frequency_gain_and_repetition_noise():
    rng=np.random.default_rng(114)
    x=np.resize(rng.normal(size=20)+1j*rng.normal(size=20),256)
    def iq(y):
        return np.stack((y.real,y.imag))[None]
    clean=m.measure(iq(x))
    smoky=x+.2*(rng.normal(size=256)+1j*rng.normal(size=256))
    shifted=.7j*smoky*np.exp(.023j*np.arange(256))
    np.testing.assert_allclose(m.measure(iq(shifted)),m.measure(iq(smoky)),atol=1.e-10)
    assert clean<m.measure(iq(smoky))
    with pytest.raises(ValueError):
        m.measure(np.zeros((1,2,256)))


def test_within_device_fit_and_explicit_conditional_gaussians():
    rng=np.random.default_rng(1141)
    n=8
    t=rng.normal(size=(n,5))
    a,b=rng.normal(size=(2,n,5,12))
    a+=t[:,:,None]*rng.normal(size=12)
    np.testing.assert_allclose(m.within(a,t),m.within(a+rng.normal(size=(n,1,12)),t+np.arange(n)[:,None]))
    A,B=a.reshape(-1,12),b.reshape(-1,12)
    cov,alpha=m.views.covariance(A,B,n)
    joint=m.views.fit_views(A,B,n)
    level=np.r_[t.mean(),t.min(),t.max(),np.quantile(t,[.25,.5,.75])]
    rule=(joint,m.coefficients(A,B,a,b,t),level)
    z=rng.normal(size=(3,7,n))
    z[:,6]=np.array([t.mean(),t.min()-7.,t.max()+1.])[:,None]
    x=m.views.pairs(z[:,:6])[1]
    table=m.all_claims(np.zeros(3),z,rule)
    np.testing.assert_allclose(table[0,:,2],table[0,:,0],atol=1.e-10)
    for j,quality in enumerate([t.mean(),t.min(),t.max()]):
        u=(1.-alpha)*(quality-t.mean())
        pos=A.mean(0)+u*m.within(a,t)
        neg=B.mean(0)+u*m.within(b,t)
        expected=(x[j]-.5*(pos+neg))@np.linalg.solve(cov,pos-neg)/2.
        np.testing.assert_allclose(table[j,:,2],expected,atol=1.e-10)
    z[0,6,0]+=1.
    with pytest.raises(ValueError):
        m.all_claims(np.zeros(3),z,rule)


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
    target=tmp_path/'r114'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_quality'))==(m.ARMS,m.PRIMARY)
