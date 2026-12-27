import numpy as np
import pytest

from experiments.osr import named_neighbor as m,named_link as ref,band_span
from experiments.osr.score import methods


def test_joint_match_uses_one_support_and_respects_permutation():
    x=np.zeros((8,1,4))
    x[0,0]=[.9,.1,.1,.8]
    x[1:,0]=[.1,.9,.4,.8]
    w=np.ones(7)/7.
    a=m.matches(x,w,2)
    np.testing.assert_allclose(a,[[[.81,.64],[.09,.64]]])
    np.testing.assert_allclose(a,m.matches(x[:,:,[1,0,3,2]],w,2))
    with pytest.raises(ValueError):
        m.matches(x[:,:,:3],w,2)


def test_reliability_excludes_self_and_spectrum_matches_8_bin_windows():
    rng=np.random.default_rng(110)
    iq=rng.normal(size=(12,2,256))
    raw=iq[:,0]+1j*iq[:,1]
    f=np.fft.fftshift(np.fft.fft(raw,norm='ortho'),axes=1)[:,48:-48]
    blocks=np.lib.stride_tricks.sliding_window_view(f,8,axis=1)[:,::4]
    a=blocks/np.linalg.norm(blocks,axis=2,keepdims=True)
    expected=(np.abs((a[:,None]*a[None].conj()).sum(3))**4).mean(2)
    x=rng.normal(size=(12,m.DEPTH,320)).astype('f')
    x[:,band_span.DEPTH-4:band_span.DEPTH-2]=band_span.spectrum(iq)
    k=m.channels(x,x)
    np.testing.assert_allclose(k[0],expected,atol=1.e-7)
    np.testing.assert_allclose(m.channels(x[:1],x[1:]),k[:,:1,1:],atol=1.e-9)
    w=m.weights(k[1:],4)
    assert w.sum()==pytest.approx(1.) and min(w)>=.5/7
    np.testing.assert_allclose(m.weights(k[1:]+700*np.eye(12),4),w,atol=1.e-10)
    with pytest.raises(ValueError):
        m.weights(k[1:],5)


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
    target=tmp_path/'r110'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_neighbor'))==(m.ARMS,m.PRIMARY)
