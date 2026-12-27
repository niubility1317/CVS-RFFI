import numpy as np
import pytest

from experiments.osr import named_boundary as m,named_link as ref,band_span
from experiments.osr.score import methods


def sample(fir,delay,offset,gain,disturbance=0.):
    t=np.arange(256)-delay
    u=t[:,None]-m.tx.LAGS
    a=np.where(u<200,m.tx.ideal(u,False),m.tx.ideal(u,True))@fir
    a[200+delay]+=disturbance
    z=a*gain*np.exp(1j*offset*t)
    return np.stack((z.real,z.imag))


def test_withheld_transition_sees_only_unexplained_disturbance():
    rng=np.random.default_rng(117)
    h=rng.normal(size=11)+1j*rng.normal(size=11)
    for d in (0,24):
        a,b=m.describe(np.stack([sample(h,d,.03,2j,v) for v in (0.,1.)]),d).reshape(2,2,2,11)
        np.testing.assert_allclose(a[1],0.,atol=1.e-7)
        assert np.linalg.norm(b[1])==pytest.approx(1.)
        np.testing.assert_allclose(np.delete(b[1],5,axis=1),0.,atol=1.e-9)
    with pytest.raises(ValueError):
        m.describe(np.zeros((1,2,256)),0)


def test_complex_gain_frequency_and_delay_cancel_in_projector():
    rng=np.random.default_rng(71)
    h=rng.normal(size=11)+1j*rng.normal(size=11)
    x=np.zeros((4,2,320))
    for j,d in enumerate((0,24)):
        a=[sample(h,d,f,g,v) for f,g,v in [(0.,1.,1.),(.012,-1.7j,1.),(-.06,1.-2j,1.),(0.,1.,0.)]]
        x[:,j,:m.WIDTH]=m.describe(np.stack(a),d)
    g,diag=m.edge_grams(x,x)
    np.testing.assert_allclose(g[:,:3,:3],1.,atol=1.e-6)
    np.testing.assert_allclose(diag,g.diagonal(axis1=1,axis2=2),atol=1.e-10)
    assert np.linalg.eigvalsh(g).min()>-1.e-9 and g[1,0,3]<1.e-9
    np.testing.assert_allclose(m.edge_grams(x[:1],x[2:])[0],g[:,:1,2:],atol=1.e-9)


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
    target=tmp_path/'r117'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_boundary'))==(m.ARMS,m.PRIMARY)
