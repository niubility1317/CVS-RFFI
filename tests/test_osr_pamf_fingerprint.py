import numpy as np
import pytest

from experiments.osr import pamf_fingerprint as m, named_link as ref, band_span
from experiments.osr.score import methods, opening_rows


def test_projection_preserves_scores_even_with_dependent_rows():
    rng = np.random.default_rng(21)
    z = m.unit(rng.normal(size=(7, 160)))
    w = rng.normal(size=(6, 160))
    w[-1] = w[1]
    a, b, rank = m.decompose(z, w)
    assert rank == 5
    np.testing.assert_allclose(a @ w.T, z @ w.T, atol=1e-12)
    np.testing.assert_allclose((a*b).sum(1), 0, atol=1e-12)
    np.testing.assert_allclose(a+b, z, atol=1e-12)
    with pytest.raises(ValueError):
        m.decompose(z, w.T)


def test_dual_path_readout_and_sig_order(monkeypatch):
    rng = np.random.default_rng(101)
    x = rng.normal(size=(2, 2, 256))
    class Weights:
        def detach(self): return self
        def cpu(self): return np.eye(6, 160)
    from types import SimpleNamespace as NS
    reader = NS(core=NS(id_backbone=NS(cls_head=NS(weight=Weights()))))
    f = {k:rng.normal(size=(2,d)) for k,d in [('z_id',320),('sig_views',672),('pa_local',320)]}
    monkeypatch.setattr(m.six, 'encode', lambda *args:(f,np.ones((2,3))))
    def stub(raw, restored, encoder):
        for i,v in enumerate((raw,restored)):
            assert encoder(v,bool(i))[2].shape==(2,3)
        return np.zeros((2,m.six.DEPTH,320))
    monkeypatch.setattr(m.six, 'extract', stub)
    def encode(v,path):
        fields, native = m.encode(reader,v,'cpu',2)
        return None,fields,native
    features = m.extract(x,x,encode)
    z,p,r,a,b,c,pa = m.components(features)
    np.testing.assert_allclose(p[:,6:160],0)
    np.testing.assert_allclose(r[:,:6],0)
    np.testing.assert_allclose(c[:,112:]*np.sqrt(2),m.unit(f['sig_views'][:,448:560]),atol=2e-7)
    with pytest.raises(ValueError):
        m.components(features[:, :-1])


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
    target=tmp_path/'fingerprint'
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
        np.testing.assert_allclose(table[:,0,1:12],table[:,1,1:12])
        np.testing.assert_allclose(table[:,0,-4],table[:,1,-4])
        if n==6:
            np.testing.assert_allclose(table[:,:,-1],table[:,:,-2])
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
            assert v['margin']==pytest.approx(g['score'][i,-1])
        np.testing.assert_allclose(g['score'][:,5:],table[ids,ids])
        with pytest.raises(ValueError):
            m.verify_bound(out,8,g,ids[::-1])
    assert methods(dict(verifier='device_predictive',predictive_model='pamf_fingerprint'))==(m.ARMS,m.PRIMARY)


    with np.load(out/'pred-6.npz') as g, np.load(out/'pred-8.npz') as h:
        y = ids.copy()
        roster = [str(i) for i in range(9)]
        prev = {('practical',6):(ids,g['score'])}
        opened,_ = opening_rows(target,'practical',8,6,ids,y,ids,h['score'],prev,
                                m.ARMS,roster,8,cohort=True,separate=True)
        assert len(opened)==9*len(m.ARMS)


def test_class_equal_auc_with_ties_and_unequal_packet_counts():
    from experiments.osr.fingerprint_metrics import device_pairs
    y = np.array([0,0,1,2,2,2])
    scores = np.array([1,1,0,1,0,0])[:,None]
    pairs = device_pairs(scores,y,2)
    np.testing.assert_allclose(pairs[:,0,0], [5/6,1/3])
