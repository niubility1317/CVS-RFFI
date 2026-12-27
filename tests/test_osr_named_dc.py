import numpy as np
import pytest

from experiments.osr import named_dc as m,named_link as ref,band_span
from experiments.osr.score import methods


def test_closure_removes_common_gain_delay_and_cfo_but_tracks_center_phase():
    rng=np.random.default_rng(1040)
    y=rng.normal(size=20)+1j*rng.normal(size=20)
    def packet(x):
        return np.stack((x.real,x.imag))[None]
    x=np.resize(y,256)
    one=m.describe(m.spectra(packet(x),0))
    shifted=.6j*np.resize(np.roll(y,7),256)*np.exp(.035j*np.arange(256))
    np.testing.assert_allclose(m.describe(m.spectra(packet(shifted),0)),one,atol=1.e-10)
    raw=np.roll(x,24)
    np.testing.assert_allclose(m.describe(m.spectra(packet(raw),24)),one,atol=1.e-10)
    changed=np.fft.fft(y)
    changed[0]*=-1.
    other=m.describe(m.spectra(packet(np.resize(np.fft.ifft(changed),256)),0))
    np.testing.assert_allclose(one[:,0],other[:,0],atol=1.e-10)
    np.testing.assert_allclose(one[:,1:],-other[:,1:],atol=1.e-10)
    with pytest.raises(ValueError):
        m.describe(m.spectra(np.zeros((1,2,256)),0))


def test_combination_is_psd_and_diagonal_is_consistent():
    rng=np.random.default_rng(1041)
    x=np.zeros((25,2,320))
    for i in range(2):
        x[:,i,:m.WIDTH]=m.describe(m.spectra(rng.normal(size=(25,2,256)),0))
    K,d=m.dc_grams(x,x)
    np.testing.assert_allclose(d,K.diagonal(axis1=1,axis2=2))
    assert np.linalg.eigvalsh(K).min()>-1.e-9
    np.testing.assert_allclose(m.dc_grams(x[:1],x[1:])[0],K[:,:1,1:],atol=1.e-10)


def test_packet_model_preserves_autonomous_and_named_controls(tmp_path):
    rng=np.random.default_rng(933)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    x[:,:,-2:,0]=np.abs(x[:,:,-2:,0])+1.e-4
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=previous=None
    q=x[8]
    cfg=dict(branch_ref='r76',splits=['s6','s8'])
    ids=np.arange(len(q))
    target=tmp_path/'r104'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_dc'))==(m.ARMS,m.PRIMARY)
