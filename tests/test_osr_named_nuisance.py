import numpy as np
import pytest

from experiments.osr import named_nuisance as m,named_link as ref,band_span
from experiments.osr.score import methods


@pytest.mark.parametrize("k",[4,5])
def test_kernel_form_matches_explicit_features_and_erases_within_device_trend(k):
    rng=np.random.default_rng(k)
    size=6*k
    x=rng.normal(size=(6,size,17))
    q=rng.normal(size=(6,4,17))
    quality=rng.normal(size=size)+np.repeat(np.arange(6),k)
    current=np.array([-25.,0.,1.,30.])
    model=m.Direction(x@x.transpose(0,2,1),quality,k)
    kernels,diag=model.transform(q@x.transpose(0,2,1),(q*q).sum(2),current)
    center=quality.reshape(-1,k)
    r=(center-center.mean(1,keepdims=True)).ravel()
    for i,(bank,query) in enumerate(zip(x,q)):
        slope=r@bank/(r@r)
        unit=slope/np.linalg.norm(slope)
        projected=lambda a:a-(a@unit)[:,None]*unit
        adjusted=lambda a,t:a-(np.clip(t,quality.min(),quality.max())-quality.mean())[:,None]*slope
        for j,b,v in [(i,projected(bank),projected(query)),(i+6,adjusted(bank,quality),adjusted(query,current))]:
            np.testing.assert_allclose(b@b.T,model.gram[j],atol=1.e-10)
            np.testing.assert_allclose(v@b.T,kernels[j],atol=1.e-10)
            np.testing.assert_allclose((v*v).sum(1),diag[j],atol=1.e-10)
            np.testing.assert_allclose(r@b,0.,atol=1.e-10)


def test_no_variation_inside_devices_means_no_correction():
    k=np.stack([np.eye(15)]*6)
    model=m.Direction(k,np.repeat([1.,5.,7.],5),5)
    np.testing.assert_array_equal(model.gram,np.concatenate((k,k)))
    with pytest.raises(ValueError):
        model.transform(k,k.diagonal(axis1=1,axis2=2),np.ones(14))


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
    target=tmp_path/'r116'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_nuisance'))==(m.ARMS,m.PRIMARY)
