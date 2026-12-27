import numpy as np
import pytest

from experiments.osr import named_sensitivity as m,named_link as ref,band_span
from experiments.osr.score import methods


def test_probes_preserve_power_and_commute_with_gain_and_rotation():
    rng=np.random.default_rng(123)
    iq=rng.normal(size=(3,2,256)).astype('f')
    x=m.perturb(iq).reshape(4,3,2,256)
    energy=lambda t:(t**2).sum(-2).mean(-1)
    for v in x:
        np.testing.assert_allclose(energy(v),energy(iq),rtol=1.e-6)
    for v in x[2:]:
        np.testing.assert_allclose((v**2).sum(1),(iq**2).sum(1),rtol=1.e-6)
    rotated=lambda v:np.stack((-v[:,1],v[:,0]),1)*2.
    np.testing.assert_allclose(m.perturb(rotated(iq)),rotated(m.perturb(iq)),atol=1.e-6)
    np.testing.assert_allclose(m.perturb(iq[:1]),x[:,0],atol=1.e-7)
    const=np.ones((1,2,256),dtype='f')
    np.testing.assert_allclose(m.perturb(const),np.repeat(const,4,axis=0))
    with pytest.raises(ValueError):
        m.perturb(np.zeros_like(iq))


def test_signed_derivatives_are_separate_per_path_and_exclude_std():
    rng=np.random.default_rng(329)
    f={}
    for key,w in zip(('z_id','t_emb','f_emb','pa_local','sig_views'),(160,160,160,160,336)):
        x=rng.normal(size=(8,2*w))
        for u in np.split(x,3 if key=='sig_views' else 1,axis=1):
            d=u.shape[1]//2
            u[:,:d]=0.
            u[0:2,0]=1.
            u[4:6,1]=-2.
        f[key]=x
    a=m.slopes(f).reshape(2,2,-1)
    np.testing.assert_allclose((a*a).sum(2),7.)
    assert np.all(a[:,0,0]==1.) and np.all(a[:,1,1]==-1.)
    x=np.zeros((2,m.ROWS,320))
    x.reshape(2,-1)[:,:4*m.WIDTH]=np.tile(a.reshape(2,-1),2)
    x[1].reshape(-1)[2*m.WIDTH:3*m.WIDTH]*=-1
    v=m.descriptors(x)
    np.testing.assert_allclose((v[:,0]*v[:,1]).sum(1),[0.,1.],atol=1.e-12)
    np.testing.assert_allclose((v*v).sum(-1),1.)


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
    target=tmp_path/'r123'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_sensitivity'))==(m.ARMS,m.PRIMARY)
