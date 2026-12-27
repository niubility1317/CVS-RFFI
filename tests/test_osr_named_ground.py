import numpy as np
import pytest
import torch
from experiments.osr import named_ground as m,named_link as ref,band_span
from experiments.osr.score import methods
from experiments.pamf_ground import train as t, features as f


def test_training_contract_disjoint_and_source_role_restricted(tmp_path):
    counts={'L_s':6300,'U_s':56700,'V':27000}
    ids={k:list(range(300000*i,300000*i+count)) for i,(k,count) in enumerate(counts.items())}
    c=dict(schema='core90_game_source_roles_v1',classes=t.OLD,source_rxs=t.RXS,source_days=t.DAYS,
           checkpoint_init='scratch_only',target_access_before_freeze=False,counts=counts,role_ids=ids)
    t.check_contract(c)
    for role in ['U_s','target','query','OE','novel']:
        with pytest.raises(ValueError):
            t.source_rows(tmp_path,c,role)
    for key,value in [('source_rxs',[0,1,3,4,8]),('target_access_before_freeze',True),('classes',['new']*6)]:
        with pytest.raises(ValueError):
            t.check_contract(dict(c,**{key:value}))
    ids['L_s'][10]=ids['V'][0]
    with pytest.raises(ValueError):
        t.check_contract(c)


def test_domain_episodes_and_gradient_to_feature_extractor():
    seen=np.zeros((15,6,70),int)
    for d,e,i,j in t.episodes(t.STEPS,t.SEED):
        assert d//3!=e//3 and d%3!=e%3
        for u in list(i)+list(j):
            assert len(set(u))==5
        seen[d,np.arange(6)[:,None],i]+=1
    assert (seen==4).all()
    torch.manual_seed(99)
    net=f.Fingerprint()
    a=torch.randn(2,15,6,70,2,3)
    sample=a[:,d,torch.arange(6)[:,None],torch.tensor(i)]
    assert sample.shape==(2,6,5,2,3)
    z=net(torch.randn(60,136,45)).reshape(2,6,5,64)
    open_loss,metric,gap=t.objective(z[0],z[1],'pamf_open')
    closed=t.objective(z[0],z[1],'pamf_metric')[0]
    torch.testing.assert_close(closed,metric)
    torch.testing.assert_close(open_loss,metric+.5*gap)
    open_loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in net.parameters())


def test_export_has_only_parameters_and_is_batch_independent(tmp_path):
    torch.manual_seed(334)
    net=f.Fingerprint().eval()
    iq=torch.randn(7,136,64)
    folder=tmp_path/'deploy'
    folder.mkdir()
    for arm in f.ARMS:
        f.export(net,folder/(arm+'.npz'))
    check=m.Extract(folder,'cpu')
    raw=f.crop(iq,True)
    assert torch.equal(raw,iq[:,:,16:61])
    torch.testing.assert_close(net(raw),check.nets[0](raw))
    torch.testing.assert_close(net(raw)[:1],net(raw[:1]),atol=1.e-5,rtol=1.e-5)
    with np.load(folder/'pamf_open.npz') as state:
        values=dict(state)
        assert set(values)==set(dict(net.named_parameters()))
    np.savez(tmp_path/'bad.npz',**values,source_features=np.ones(3))
    with pytest.raises(ValueError):
        f.load(tmp_path/'bad.npz','cpu')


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
    target=tmp_path/'r124'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_ground'))==(m.ARMS,m.PRIMARY)
