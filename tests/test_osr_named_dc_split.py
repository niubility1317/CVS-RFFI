import numpy as np
import pytest

from experiments.osr import named_dc_split as m,named_dc as ref,band_span
from experiments.osr.score import methods


def test_known_constant_separates_from_rotating_center_and_respects_delay():
    rng=np.random.default_rng(105)
    s=rng.normal(size=20)+1j*rng.normal(size=20)
    x=np.resize(s,256)*np.exp(.022j*np.arange(256))
    def packet(a):
        return np.stack((a.real,a.imag))[None]
    expected=ref.describe(ref.spectra(packet(x),0))
    fixed=1.3+.4j
    observed=x+fixed
    split=m.separate(packet(observed),0)
    np.testing.assert_allclose(split[:,:ref.WIDTH],expected,atol=1.e-10)
    np.testing.assert_allclose(split,m.separate(packet(np.roll(observed,24)),24),atol=1.e-10)
    np.testing.assert_allclose(split,m.separate(packet(-.35j*observed),0),atol=1.e-10)
    assert split[0,-3]==pytest.approx(1.)
    assert split[0,-1]==pytest.approx(.44)
    assert split[0,-2]==pytest.approx(abs(fixed)**2/np.mean(abs(observed[40:180])**2))


def test_no_rotation_keeps_measured_center_and_rejects_invalid_inputs():
    rng=np.random.default_rng(106)
    x=np.tile(rng.normal(size=(3,2,20)),13)[:,:,:256]
    out=m.separate(x,0)
    np.testing.assert_allclose(out[:,:ref.WIDTH],ref.describe(ref.spectra(x,0)),atol=1.e-10)
    np.testing.assert_allclose(out[:,-4:],0.,atol=1.e-12)
    y=m.separate(x+1.e-6*rng.normal(size=x.shape),0)
    assert np.isfinite(y).all() and ((y[:,-3]>=0.)&(y[:,-3]<=1.)).all()
    with pytest.raises(ValueError):
        m.separate(np.zeros_like(x),0)
    with pytest.raises(ValueError):
        m.separate(x*np.nan,0)
    with pytest.raises(ValueError):
        m.observations(np.zeros((3,8,6)))


def test_packet_model_preserves_autonomous_and_named_controls(tmp_path):
    rng=np.random.default_rng(933)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    x[:,:,-4:,0]=np.abs(x[:,:,-4:,0])+1.e-4
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=previous=None
    q=x[8]
    cfg=dict(branch_ref='r76',splits=['s6','s8'])
    ids=np.arange(len(q))
    target=tmp_path/'r105'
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
        np.testing.assert_allclose(z[:,:8],original,atol=1.e-10)
        np.testing.assert_allclose(s,baseline,atol=1e-10)
        table=model.table(s,z)
        direct=previous.table(baseline,original)
        np.testing.assert_allclose(table[:,:,:2],direct[:,:,[0,2]],atol=1.e-10)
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_dc_split'))==(m.ARMS,m.PRIMARY)
