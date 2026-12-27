import numpy as np
import pytest

from experiments.osr import named_scatter as m,partial_identity as ref,band_span
from experiments.osr.score import methods


@pytest.mark.parametrize('k',[4,5])
def test_woodbury_form_matches_dense_gaussian_density_ratio(k):
    rng=np.random.default_rng(950+k)
    d,n=13,6
    x=rng.normal(size=(n*k,d))
    probes=rng.normal(size=(11,d))
    model=m.ScatterDensity(x@x.T,k)
    score=model.scores(probes@x.T)
    q=probes-x.mean(0)
    for i,block in enumerate((x-x.mean(0)).reshape(n,k,d)):
        delta=q-block.mean(0)
        for j,local in enumerate((0.,np.cov(block.T))):
            C=model.noise*np.eye(d)+local
            expected=((q*q).sum(1)/model.noise-((delta@np.linalg.inv(C))*delta).sum(1)
                      -np.linalg.slogdet(C/model.noise)[1])/2.
            np.testing.assert_allclose(score[:,j,i],expected,atol=1.e-10)
    np.testing.assert_allclose(model.scores(probes[:1]@x.T),score[:1],atol=1.e-10)
    perm=np.arange(n*k).reshape(n,k)[:,::-1].ravel()
    other=m.ScatterDensity(x[perm]@x[perm].T,k)
    np.testing.assert_allclose(other.scores(probes@x[perm].T),score,atol=1.e-10)


def test_missing_packet_statistics_and_corrupt_input_are_rejected():
    with pytest.raises(ValueError):
        m.all_claims(np.zeros(4),np.zeros((4,2,6)),None)
    with pytest.raises(ValueError):
        m.ScatterDensity(np.full((30,30),np.nan),5)
    equal=m.ScatterDensity(np.zeros((30,30)),5)
    np.testing.assert_allclose(equal.scores(np.zeros((1,30))),0.)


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
    target=tmp_path/'r95'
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
        baseline,_,_,original=previous.gate.full(q)
        file=out/f'state-{n}.npz'
        model.save(file)
        model=m.Membership.load(file)
        s,h,w,z=model.gate.full(q)
        np.testing.assert_allclose(z[:,:2],original,atol=1.e-10)
        np.testing.assert_allclose(s,baseline,atol=1e-10)
        table=model.table(s,z)
        params=model.gate.params
        fitted,_=m.proxy.calibration(model.gate.gram)
        np.testing.assert_allclose(fitted,params[f'proxy_{n}'],atol=1.e-10)
        direct=m.proxy.all_claims(s[:,4],z[:,:2],m.proxy.rules(params,n))
        np.testing.assert_allclose(table[:,:,0],direct[:,:,2],atol=1.e-10)
        np.testing.assert_allclose(model.verify_all(q[0],space=m.SPACE),table[0],atol=1e-10)
        decision=model.verify_one(q[0],space=m.SPACE)
        assert decision['margin']==pytest.approx(s[0,7])
        with pytest.raises(ValueError):
            model.verify_claim(q[0],'absent',space=m.SPACE)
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_scatter'))==(m.ARMS,m.PRIMARY)
