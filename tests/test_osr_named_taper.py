import numpy as np
import pytest

from experiments.osr import named_taper as m,named_link as ref,band_span
from experiments.osr.score import methods


def test_decode_complex_transition_and_suppress_uncertain_evidence():
    h=np.zeros(11,dtype=complex)
    h[3:6]=[.1j,.4,1.]
    c=np.linspace(-.6,.6,11)*(1+1j)
    filt=np.convolve(c*m.DELTA,h)[5:16]
    train=m.edge.TRAIN@h
    actual=m.directions(train[None],filt[None],np.array([0.]))
    D=np.column_stack([np.convolve(v*m.DELTA,h)[5:16] for v in np.eye(11)])
    expected=np.linalg.lstsq(np.vstack((D,np.linalg.norm(D)/np.sqrt(11)*np.eye(11))),
                            np.r_[filt,np.zeros(11)],rcond=None)[0]
    np.testing.assert_allclose(actual[0],expected/np.linalg.norm(expected),atol=1.e-8)
    assert np.linalg.norm(m.directions(train[None],filt[None],np.array([.1])))<np.linalg.norm(actual)


def test_global_frequency_and_gain_cancel_but_local_sign_remains():
    h=np.arange(11)+1j*np.arange(11)[::-1]
    def sample(delay,omega,gain,sign):
        t=np.arange(256)-delay
        i=t[:,None]-m.edge.tx.LAGS
        y=np.where(i<200,m.edge.tx.ideal(i,False),m.edge.tx.ideal(i,True))@h
        y[m.edge.EDGE+delay]+=sign*np.linspace(-1.,1.,11)
        a=y*gain*np.exp(1j*omega*t)
        return np.stack((a.real,a.imag))
    x=np.zeros((4,2,320))
    for j,d in enumerate((0,24)):
        a=[sample(d,f,g,v) for f,g,v in [(0.,1.,1.),(.012,-1.7j,1.),(-.06,1.-2j,1.),(0.,1.,-1.)]]
        x[:,j,:m.WIDTH]=m.describe(np.stack(a),d)
    amp,signed=m.descriptors(x)
    np.testing.assert_allclose(amp@amp.T,1.,atol=1.e-5)
    np.testing.assert_allclose(signed@signed[0],[1,1,1,-1],atol=1.e-5)
    with pytest.raises(ValueError):
        m.describe(np.zeros((1,2,256)),0)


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
    target=tmp_path/'r118'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_taper'))==(m.ARMS,m.PRIMARY)
