import numpy as np
import pytest
import torch
from experiments.pamf_open_ground import metrics, model, source, worker


def test_perfect_and_collapsed_ties():
    z = np.broadcast_to(np.eye(6)[None,:,None,:],(15,6,20,6)).copy()
    t = metrics.threshold(z[:,:4])
    ans = metrics.evaluate(z,t,(4,5))
    assert ans['S']==ans['pair_id']==ans['ccr10']==ans['auc']==ans['oscr']==1
    assert ans['domains']==120 and ans['loss']==0
    z.fill(1)
    tied = metrics.evaluate(z,.9,())
    assert tied['auc']==tied['pair_id']==.5 and tied['oscr']==.125
    assert tied['S']==tied['ccr10']==0 and tied['closed4']==.25


def test_known_perfect_and_two_unenrolled_devices_indistinguishable():
    z = np.broadcast_to(np.eye(6)[None,:,None,:],(15,6,12,6)).copy()
    z[:,5]=z[:,4]
    a = metrics.evaluate(z,.9,(4,5))
    assert a['auc']==a['oscr']==1 and a['S']==0 and a['pair_id']==.5
    with pytest.raises(ValueError):
        metrics.evaluate(z,.9,(5,5))
    z[0,0,0,0]=np.nan
    with pytest.raises(ValueError):
        metrics.evaluate(z,.9,(4,5))


def test_no_hidden_labels_or_cross_role_reuse(tmp_path):
    for role in ('U_s','target','test','OE'):
        with pytest.raises(ValueError):
            source.source_rows(tmp_path,{},role)
    counts = dict(L_s=6300,U_s=56700,V=27000)
    ids = {k:list(range(i*100000,i*100000+n)) for i,(k,n) in enumerate(counts.items())}
    c = dict(schema='core90_game_source_roles_v1',classes=source.OLD,source_rxs=source.RXS,
             source_days=source.DAYS,checkpoint_init='scratch_only',target_access_before_freeze=False,
             counts=counts,role_ids=ids)
    source.check_contract(c)
    ids['L_s'][1]=ids['V'][1]
    with pytest.raises(ValueError):
        source.check_contract(c)


@pytest.mark.parametrize('n',[4,6])
def test_episodes_and_gradient(n):
    rng = torch.Generator().manual_seed(14)
    torch.set_num_threads(1)
    hits = np.zeros((15,n,70),int)
    for d,e,i,j,(a,b) in worker.episodes(n):
        assert d//3!=e//3 and d%3!=e%3
        assert 0<=a<n and 0<=b<n and a!=b
        hits[d,np.arange(n)[:,None],i]+=1
    assert np.all(hits==4)
    x = torch.randn(2,n,5,sum(model.WIDTHS),generator=rng)
    net = model.Fingerprint()
    for mode in model.MODES:
        net.zero_grad()
        loss,metric,risk = model.objective(net,x,mode,(a,b))
        loss.backward()
        assert all(q.grad is not None and q.grad.isfinite().all() and q.grad.norm()>0 for q in net.parameters())
        if mode=='rank':
            mean = risk
        if mode=='tail':
            assert risk > mean


@pytest.mark.parametrize("mode",model.ANCHORED[:4])
def test_preserve_fixed_feature_and_train_residual(mode):
    torch.manual_seed(99)
    net=model.Fingerprint(mode)
    x=torch.randn(2,4,5,sum(model.WIDTHS)+160)
    z=net(x)
    a=x[...,:160] if mode.startswith("time") else x[...,-160:]
    a=torch.nn.functional.normalize(a,dim=-1)
    h=torch.nn.functional.normalize(net.encoder(x[...,:-160]),dim=-1)
    expected=.75*(a[0]*a[1]).sum(-1)+.25*(h[0]*h[1]).sum(-1)
    torch.testing.assert_close(expected,(z[0]*z[1]).sum(-1))
    loss,*_=model.objective(net,x,mode,(1,3))
    loss.backward()
    assert all(v.grad.isfinite().all() and v.grad.norm()>0 for v in net.parameters())
    fields=worker.unpack(x[0,0,:,:-160],x[0,0,:,-160:],net,True)
    np.testing.assert_allclose(fields["fp"],z[0,0].detach().numpy(),atol=1e-6)


@pytest.mark.parametrize("mode",model.BOUNDED)
def test_bounded_geometry(mode):
    torch.manual_seed(117)
    net=model.Fingerprint(mode)
    x=torch.randn(2,4,5,sum(model.WIDTHS)+160)
    z=torch.nn.functional.normalize(x[...,-160:],dim=-1)
    out=net(x)
    assert out.shape==z.shape
    limit=1/1.01**.5 if mode.startswith("tangent") else 2*(.5**.5)/1.5
    assert torch.all((out*z).sum(-1)>=limit-1e-6)
    if mode.startswith("contract"):
        altered=x.clone()
        altered[...,:-160]=0
        torch.testing.assert_close(net(altered),out)
    loss,*_=model.objective(net,x,mode,(0,3))
    loss.backward()
    assert all(v.grad.isfinite().all() and v.grad.norm()>0 for v in net.parameters())


def test_strict_fold_and_balanced_coverage():
    from experiments.pamf_open_ground.strict import plan, fold_ids
    grid=np.arange(6300).reshape(15,6,70)
    for held in ((0,1),(2,3),(4,5)):
        seen,ix=fold_ids(grid,held)
        assert not set(seen).intersection(held)
        assert not set(ix.ravel()).intersection(grid[12:].ravel())
        assert not set(ix.ravel()).intersection(grid[:,held,:].ravel())
        for epoch in (0,19):
            records=[]
            for d,e,i,j in plan(epoch):
                assert d//3!=e//3 and d%3!=e%3
                records.extend(ix[d,np.arange(4)[:,None],i].ravel())
                records.extend(ix[e,np.arange(4)[:,None],j].ravel())
            assert len(records)==len(set(records))==3360
            assert set(records)==set(ix.ravel())


def test_strict_rx8_only_and_no_matching_day():
    z=np.broadcast_to(np.eye(6)[None,:,None,:],(15,6,20,6)).copy()
    cases=list(metrics.paired_scores(z,held_rx=True))
    assert len(cases)==24
    assert all(d<12<=e and d%3!=e%3 for d,e,_ in cases)
    tau=metrics.threshold(z[:12,:4])
    z[12:,:,5:]=z[12:,::-1,5:].copy()
    row=metrics.evaluate(z,tau,(4,5),held_rx=True)
    assert row['S']==0 and row['domains']==24 and row['S_by_rx']==[0.]
    assert metrics.threshold(z[:12,:4])==tau


def test_augment_factorial_and_separate_seen_rx():
    from experiments.pamf_open_ground.strict import augment
    iq=torch.randn(7,2,256)
    def sample(mode):
        return augment(iq,mode,torch.Generator().manual_seed(5))
    torch.testing.assert_close(sample('phase').square().sum(1),iq.square().sum(1))
    torch.testing.assert_close(sample('both')-sample('phase'),sample('noise')-iq)
    z=np.broadcast_to(np.eye(6)[None,:,None,:],(12,6,16,6)).copy()
    row=metrics.evaluate(z,.5,(0,1))
    assert row['domains']==72 and row['S']==1
    np.testing.assert_allclose(row['S_by_rx'],1)
    with pytest.raises(ValueError):
        metrics.evaluate(z,.5,(0,1),held_rx=True)


def test_centered_training_domain_and_no_batch_state():
    from experiments.pamf_open_ground.centered import fit_stats,shifted,check_parent
    z=torch.randn(3360,160)
    with pytest.raises(ValueError):
        fit_stats(z[:3000])
    state=fit_stats(z)
    q=state['basis']
    torch.testing.assert_close(q@q.T,torch.eye(8))
    rows=shifted(z[:8],state)
    for key,first in shifted(z[:1],state).items():
        torch.testing.assert_close(first,rows[key][:1],atol=1.e-6,rtol=1.e-6)
    info=dict(row='ce_hold01',init='scratch',prior_checkpoint_reads=0,seed=source.SEED,
              trained=[2,3,4,5],held=[0,1],rx_train=[1,3,4,6],rx_held=8,observations=3360,
              epochs=20,updates=720,U_reads=0,target_reads=0)
    check_parent(info,'ce_hold01',(0,1),[2,3,4,5])
    for field,bad in [('held',[2,3]),('rx_train',[1,3,4,8]),('U_reads',1),('prior_checkpoint_reads',1)]:
        with pytest.raises(ValueError):
            check_parent(dict(info,**{field:bad}),'ce_hold01',(0,1),[2,3,4,5])


def test_virtual_identity_proxies_are_training_conditioned_and_matched():
    from experiments.pamf_open_ground.virtual import Bank, identity_loss, profiles
    train=torch.randn(12,4,70,2,256,generator=torch.Generator().manual_seed(44))
    with pytest.raises(ValueError):
        Bank(train[:10],'physics')
    p=Bank(train,'physics')
    m=Bank(train,'mix')
    r=Bank(train,'random')
    assert not torch.equal(p.delta,r.delta)
    torch.testing.assert_close(p.delta.abs().square().mean(-1),r.delta.abs().square().mean(-1))
    assert not p.delta[...,200:].abs().any()
    with pytest.raises(ValueError):
        p.batch(1,2)
    with pytest.raises(ValueError):
        p.batch(1,4)
    for _ in range(6):
        a,b=p.batch(1,5),m.batch(1,5)
        assert torch.equal(a,b) and a.shape==(24,2,256)
        torch.testing.assert_close(a.square().sum(1).mean(1),torch.ones(24))
    assert (p.draws==1).all()
    v=profiles('physics')[1]
    np.testing.assert_allclose(v.mean(1),0,atol=1e-14)
    same=torch.eye(160)[:4].repeat_interleave(3,dim=0).repeat(2,1)
    assert identity_loss(same)[1].item()==1.
    same[12:]=same[12:].roll(3,0)
    assert identity_loss(same)[1].item()==0.


def test_joint_physical_competitors_and_common_cut():
    from experiments.pamf_open_ground import gap
    real=torch.eye(160)[:4].repeat_interleave(12,0).repeat(2,1)
    proxy=torch.eye(160)[4:8].repeat_interleave(3,0).repeat(2,1)
    copied=real.reshape(2,4,12,160)[:,:,:3].reshape(24,160)
    good,stats=gap.penalty(real,proxy,'crossband')
    conflict,bad=gap.penalty(real,copied,'crossband')
    assert stats[3]==1 and bad[3]==0 and conflict>good
    torch.testing.assert_close(gap.penalty(real,copied,'vband')[0],good,atol=1e-5,rtol=.001)
    with pytest.raises(ValueError):
        gap.penalty(real,None,'crossband')
    for mode in gap.MODES:
        a=torch.randn(88,160,requires_grad=True)
        b=torch.randn(24,160,requires_grad=True) if mode!='realband' else None
        loss,_=gap.penalty(a,b,mode)
        loss.backward()
        assert all(x.grad.isfinite().all() and x.grad.norm()>0 for x in (a,b) if x is not None)


def test_inference_geometry_uses_running_stats_with_gradients_and_restores_training():
    from experiments.pamf_open_ground.strict import evaluation_features
    from torch import nn
    reader=nn.Module()
    reader.features=nn.Sequential(nn.Linear(5,16),nn.BatchNorm1d(16),nn.Dropout(.5),nn.Linear(16,8))
    x=torch.randn(32,5)
    classification=reader.features(x)
    old=reader.features[1].running_mean.clone()
    z=evaluation_features(reader,x)
    torch.testing.assert_close(z[:1],evaluation_features(reader,x[:1]),atol=1.e-6,rtol=1.e-6)
    assert all(m.training for m in reader.modules()) and reader.features[1].num_batches_tracked==1
    assert torch.equal(reader.features[1].running_mean,old)
    (z.square().mean()+classification.square().mean()).backward()
    assert all(p.grad.isfinite().all() and p.grad.norm()>0 for p in reader.parameters())


def test_dual_geometry_degeneracy_endpoints_and_gradient_paths():
    from experiments.pamf_open_ground import gap
    a=torch.randn(120,160,requires_grad=True)
    b=torch.randn(120,160,requires_grad=True)
    origin=gap.penalty(a[:96],a[96:],'crossce')[0]
    for mode in gap.DUAL:
        loss,stats=gap.combine(a,a,96,mode,9)
        torch.testing.assert_close(loss,origin)
        loss,_=gap.combine(a,b,96,mode,9)
        ga,gb=torch.autograd.grad(loss,(a,b))
        assert all(t.isfinite().all() and t[:96].norm()>0 and t[96:].norm()>0 for t in (ga,gb))
    torch.testing.assert_close(gap.combine(a,b,96,'early',19)[0],origin)
    torch.testing.assert_close(gap.combine(a,b,96,'late',0)[0],origin)
    torch.testing.assert_close(gap.combine(a,b,96,'bridge',1)[0],gap.combine(b,a,96,'bridge',18)[0])


def test_strict_subspace_projection_and_whitening():
    from experiments.pamf_open_ground.subspaces import rowspace,decomposition,whiten_fit
    gen=torch.Generator().manual_seed(71)
    w=torch.randn(4,160,generator=gen)
    q=rowspace(w)
    z=torch.randn(25,160,generator=gen)
    f=decomposition(torch.randn(25,sum(model.WIDTHS),generator=gen),z,q)
    p=torch.nn.functional.normalize(w,dim=1)
    diff=(p-p.mean(0))@f['residual'].T
    assert diff.abs().max()<1e-6
    assert f['head'].shape==(25,3)
    with pytest.raises(ValueError):
        whiten_fit(z)
    u=torch.randn(3360,12,generator=gen)
    m,t=whiten_fit(u)
    assert torch.linalg.eigvalsh(t).min()>0 and m.shape==(12,)


def test_attribution_partitions_all_probes_including_ties():
    rng=np.random.default_rng(400)
    for n in [np.ones((15,6,10,16)),rng.normal(size=(15,6,10,16))]:
        a=metrics.evaluate(n,.25,(2,3),held_rx=True)
        assert sum(a[k] for k in ('S','rival_fail','known_fail','below','overlap'))==pytest.approx(1.)
        assert a['top1_all']==pytest.approx(a['S']+a['below']+a['overlap'])


def test_hardware_family_shared_deviation_is_paired_per_proxy():
    from experiments.pamf_open_ground.virtual import Bank
    x=torch.randn(12,4,70,2,256,generator=torch.Generator().manual_seed(17))
    phys=Bank(x,'physics')
    rand=Bank(x,'anonrand')
    kp=Bank(x,'kinphys')
    kr=Bank(x,'kinrand')
    parent=torch.arange(24)%4
    shared=.75*(phys.cells[:,parent]-phys.domain[:,None])
    torch.testing.assert_close(kp.delta-phys.delta,shared)
    torch.testing.assert_close(kr.delta-rand.delta,shared)
    torch.testing.assert_close(rand.delta,Bank(x,'random').delta)
    torch.testing.assert_close(kp.delta-kr.delta,phys.delta-rand.delta)
    assert torch.equal(kr.residual,phys.residual)


def test_cross_domain_competition_stopped_only_at_real_centers():
    from experiments.pamf_open_ground.competition import compare,objective
    torch.manual_seed(2834)
    a=torch.randn(112,160,requires_grad=True)
    b=torch.randn(112,336,requires_grad=True)
    loss,_=compare(a,88)
    stopped,_=compare(a,88,True)
    torch.testing.assert_close(loss,stopped)
    g=torch.autograd.grad(loss,a)[0]
    h=torch.autograd.grad(stopped,a)[0]
    assert g[:88].norm()>0 and h[:88].norm()==0
    torch.testing.assert_close(g[88:],h[88:])
    joint,_=objective(a,b,88,'jointgap')
    va,vb=torch.autograd.grad(joint,(a,b))
    assert va.norm()>0 and vb.norm()>0 and torch.isfinite(vb).all()
    with pytest.raises(ValueError):
        compare(a,87)


def test_counts_known_interference_only_after_beating_other_unseen():
    z=np.broadcast_to(np.eye(6)[None,:,None,:],(15,6,10,6)).copy()
    z[12:,2,5:]=np.eye(6)[5]+.2*np.eye(6)[2]
    z[12:,3,5:]=np.eye(6)[2]
    r=metrics.evaluate(z,.8,(2,3),held_rx=True)
    c=r['known_competitors']
    assert c['2']['counts']==[0,0,0,0,0,120] and sum(c['3']['counts'])==0
    assert c['2']['probes']==120 and r['known_fail']==.5 and r['rival_fail']==.5


def test_input_phase_correction_is_packet_local_and_distinguishes_slope():
    from experiments.pamf_open_ground.phasefix import Canonical
    m=Canonical(torch.nn.Identity(),'bothfix')
    n=torch.arange(256)
    base=m.templates[[0,43,167]][:,n%20]
    intercept=torch.tensor([[.49],[-1.1],[2.4]])
    rate=torch.tensor([[.007],[-.057],[.012]])
    def iq(z):
        return torch.stack((z.real,z.imag),dim=1)
    x=iq(base*torch.exp(1j*(rate*m.t+intercept)))
    torch.testing.assert_close(m.correct(x),iq(base),atol=2.e-5,rtol=1.e-5)
    torch.testing.assert_close(m.correct(x[:1]),m.correct(x)[:1])
    torch.testing.assert_close(m.correct(x).square().sum(1),x.square().sum(1))
    for mode,factor in [('phasefix',rate*m.t),('slopefix',intercept)]:
        net=Canonical(torch.nn.Identity(),mode)
        torch.testing.assert_close(net.correct(x),iq(base*torch.exp(1j*factor)),atol=2.e-5,rtol=1.e-5)
    with pytest.raises(ValueError):
        m.correct(torch.zeros(5,2,128))


def test_paired_weight_is_per_packet_and_transitions_are_paired():
    from experiments.pamf_open_ground.pairedphase import balance,mixture,transitions
    w=balance(.8,.95)
    assert w['balanced']==pytest.approx(.8)
    rng=np.random.default_rng(21)
    a,b=rng.normal(size=(2,100,160))
    d=dict(mixture(a,b,w))
    for key,weight in w.items():
        v=d[key]
        np.testing.assert_allclose(v@v.T,(1-weight)*metrics.unit(a)@metrics.unit(a).T+
                                   weight*metrics.unit(b)@metrics.unit(b).T,atol=1.e-6)
    z=np.broadcast_to(np.eye(6)[None,:,None,:],(15,6,10,6)).copy()
    c=z.copy()
    c[12:,2,5:]=np.eye(6)[4]
    result=transitions(c,.9,z,.9,[2,3])
    assert result=={'comparisons':240,'saved':120,'lost':0,'corrected_rank':120,'lost_rank':0}
    with pytest.raises(ValueError):
        list(mixture(a,b[:99],w))


def test_train_only_joint_geometry_preserves_single_input_scale():
    from experiments.pamf_open_ground import phasefix,gap
    torch.manual_seed(197)
    raw=torch.randn(112,160,requires_grad=True)
    corrected=torch.randn(112,160,requires_grad=True)
    expected=gap.penalty(raw[:88],raw[88:],'crossce')[0]
    for mode in phasefix.TRAIN_ONLY:
        value,_,_=phasefix.relation(raw,raw,88,mode)
        torch.testing.assert_close(value,expected)
        loss,_,_=phasefix.relation(raw,corrected,88,mode)
        torch.testing.assert_close(loss,phasefix.relation(corrected,raw,88,mode)[0])
        a,b=torch.autograd.grad(loss,(raw,corrected))
        assert all(g.norm()>0 and g.isfinite().all() for g in (a,b))
    with pytest.raises(ValueError):
        phasefix.relation(raw,corrected[:88],88,'matched')


def test_family_tasks_and_matched_sampling():
    from experiments.pamf_open_ground import virtual
    draws=[]
    for kind in virtual.GROUPED:
        rng=np.random.default_rng(123)
        for _ in range(10):
            tasks=virtual.family_cycle(rng,kind)
            assert tasks.shape==(6,4)
            assert sorted(tasks.ravel().tolist())==list(range(24))
            n=2 if kind in ('siblings','sibhalf') else 1
            for ids in tasks:
                assert (np.unique(ids%4,return_counts=True)[1]==n).all()
        draws.append(rng.integers(10**8))
    assert len(set(draws))==1


def test_reference_robustness_counts_once_per_query():
    z=np.broadcast_to(np.eye(6)[None,:,None,:],(15,6,8,6)).copy()
    # RX8 day zero has 8 eligible references, 4 of which now reject TX2.
    for ref in [1,2,4,5]:
        z[ref,2,:5]=np.eye(6)[0]
    r=metrics.evaluate(z,.9,[2,3],held_rx=True)
    assert sum(r['S_hist'])==18 and r['S_hist'][4]==3 and r['S_hist'][8]==9
    assert r['S_any']==1 and r['S_all']==.5 and r['S_majority']==pytest.approx(15/18)
    assert np.dot(r['S_hist'],np.arange(9))/(18*8)==pytest.approx(r['S'])


def test_two_receivers_preserve_epoch_and_side_isolation():
    from experiments.pamf_open_ground.strict import mixed_plan
    for epoch in range(20):
        seen=np.zeros((12,4,70),dtype=int)
        for d,e,(a,b),(left,i),(right,j) in mixed_plan(epoch,True):
            assert set(left)=={d,a} and set(right)=={e,b}
            assert len({d//3,e//3,a//3,b//3})==4 and d%3==a%3!=b%3==e%3
            for domain,ids in [(left,i),(right,j)]:
                np.add.at(seen,(domain,np.arange(4)[:,None],ids),1)
        assert (seen==1).all()


def test_mixed_references_reuse_fixed_physical_supports():
    rng=np.random.default_rng(252)
    z=rng.normal(size=(15,6,9,12))
    u=metrics.unit(z)
    for e in range(12,15):
        refs=metrics.mixed_references(e)
        selected=[(r,k) for group in refs for k,r in enumerate(group)]
        assert len(selected)==40 and set(selected)=={(r,k) for r in range(12) if r%3!=e%3 for k in range(5)}
        assert all(len({d//3 for d in group})==4 and len(set(group))==5 for group in refs)
    for i,e,s in metrics.paired_scores(z,held_rx=True,mixed=True):
        ref=metrics.unit(np.mean([u[d,:,j,:] for j,d in enumerate(metrics.mixed_references(e)[i])],axis=0))
        np.testing.assert_allclose(s,u[e,:,5:]@ref.T)
    with pytest.raises(ValueError):
        metrics.evaluate(z,.8,[0,1],mixed=True)


def test_virtual_mixed_receiver_uses_own_signal_and_donor():
    from experiments.pamf_open_ground import virtual
    x=torch.randn(12,4,70,2,256)
    bank=virtual.Bank(x,'kinrand')
    compare=virtual.Bank(x,'kinrand')
    orig=bank.batch(1,5).reshape(2,4,3,2,256)
    mix=compare.batch(np.int64(1),np.int64(5),(7,11)).reshape_as(orig)
    torch.testing.assert_close(orig[:,:,[0,2]],mix[:,:,[0,2]])
    assert (orig[:,:,1]-mix[:,:,1]).norm()>0
    ref=virtual.Bank(x,'kinrand').batch(7,11).reshape_as(orig)
    torch.testing.assert_close(ref[:,:,1],mix[:,:,1])


def test_training_calibration_excludes_the_probe_rx_and_date():
    from experiments.pamf_open_ground.calibration import three_threshold
    for e in range(15):
        refs=metrics.three_references(e)
        picks=[(d,j) for group in refs for j,d in enumerate(group)]
        assert len(picks)==len(set(picks))==(30 if e<12 else 40)
        assert all(len({d//3 for d in group})==3 and len(set(group))==5 and
                   len({d%3 for d in group})==2 for group in refs)
        assert all(d//3!=e//3 and d%3!=e%3 for d,j in picks)
    x=np.random.default_rng(29).normal(size=(12,4,70,160))
    unit=metrics.unit(x)
    observations=[]
    for e in range(12):
        for group in metrics.three_references(e):
            proto=metrics.unit(np.mean([unit[d,:,j] for j,d in enumerate(group)],axis=0))
            observations.extend(np.einsum('ijd,id->ij',unit[e,:,5:],proto).ravel())
    assert len(observations)==18720
    assert three_threshold(x)==pytest.approx(sorted(observations)[936])
    with pytest.raises(ValueError):
        three_threshold(np.zeros((12,6,70,160)))


def test_floor_uses_real_scores_only_and_symmetric_directions():
    from experiments.pamf_open_ground.calibration import floor_loss, MODES, FIXED, prefix
    torch.manual_seed(42)
    for n in (88,96):
        x=torch.randn(n+24,160,requires_grad=True)
        real=x[:n].reshape(2,4,-1,160)
        proxy=x[n:].reshape(2,4,3,160)
        swapped=torch.cat([r.flip(0).reshape(-1,160) for r in (real,proxy)])
        for mode in MODES:
            anchor=.4 if mode in FIXED+prefix.MODES else None
            a,logs=floor_loss(x,n,mode,10,anchor)
            b,_=floor_loss(swapped,n,mode,10,anchor)
            torch.testing.assert_close(a,b)
            grad=torch.autograd.grad(a,x)[0]
            assert grad.isfinite().all() and (grad.norm()==0 if mode in ("samebase","headbase","flathead","peakhead")+prefix.ODDS+prefix.DRIFT+prefix.LAYERS else grad.norm()>0)
        assert floor_loss(x,n,'floorlate',9)[0].item()==0.
        assert floor_loss(torch.cat([x[:n],torch.randn_like(x[n:])]),n,'floorall',5)[1][0]==logs[0]
        with pytest.raises(ValueError):
            floor_loss(x,n,'floorall',20)


def test_mixed_calibration_preserves_cosine_ranking():
    rng=np.random.default_rng(128)
    z=rng.normal(size=(15,6,15,20))
    for layout in (3,4):
        lo,hi=[metrics.evaluate(z,t,[2,3],held_rx=True,mixed=layout) for t in (-.15,.3)]
        assert lo['own95']>hi['own95'] and lo['reject5']<hi['reject5']
        for field in ('pair_id','top1_all','known_fail','auc','oscr'):
            assert lo[field]==hi[field]


def test_guarded_training_cutoff_counts_all_probes_and_ties():
    from experiments.pamf_open_ground.calibration import guarded_cutoff
    g=np.arange(200)/200.
    valid=np.arange(200)%2==0
    assert guarded_cutoff(g,valid,.3,.8)==.32
    g[62:67]=.31
    t=guarded_cutoff(g,valid,.3,.8)
    assert t==.31 and np.count_nonzero(valid&(g<t))-np.count_nonzero(valid&(g<.3))<=2
    assert guarded_cutoff(g,valid,.4,.1)==.4
    assert guarded_cutoff(g,valid,.3,.301)==.301


def test_anchor_is_fixed_and_quarter_loss_uses_same_episode():
    from experiments.pamf_open_ground.calibration import floor_loss, FIXED
    x=torch.randn(120,160)
    for mode in FIXED:
        assert floor_loss(x,96,mode,9)[0]==0.
        with pytest.raises(ValueError):
            floor_loss(x,96,mode,10)
    def loss(m):return floor_loss(x,96,m,11,.53)[0]
    torch.testing.assert_close(loss('fixedall'),(loss('fixedreal')+loss('fixedproxy'))/2)
    torch.testing.assert_close(loss('fixedall'),4*loss('fixedlight'))
    batch=floor_loss(x,96,'floorall',12)
    torch.testing.assert_close(floor_loss(x,96,'fixedall',12,float(batch[1][0]))[0],batch[0])
    assert not torch.isclose(batch[0],loss('fixedall'))


def test_prefix_restore_carries_optimizer_and_family_position(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from experiments.pamf_open_ground import prefix
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    def worker():
        reader=torch.nn.Linear(4,4)
        optimizer=AdamW(reader.parameters(),lr=.0003)
        bank=SimpleNamespace(rng=np.random.default_rng(5),draws=np.zeros(24,dtype=int),cycle=[])
        return reader,optimizer,CosineAnnealingLR(optimizer,720),bank
    # Exercise full serialization with a stand-in for CUDA RNG on a CPU test host.
    monkeypatch.setattr(torch.cuda,'get_rng_state',lambda:torch.tensor([1],dtype=torch.uint8))
    gpu_states=[]
    monkeypatch.setattr(torch.cuda,'set_rng_state',gpu_states.append)
    a,oa,sa,ba=worker()
    def step(net,opt,sch):
        opt.zero_grad()
        net(torch.ones(4)).square().sum().backward()
        opt.step()
        sch.step()
    for _ in range(360):
        step(a,oa,sa)
    ba.draws[:]=60
    ba.rng.permutation(24)
    root=tmp_path/'samebase_hold23'
    root.mkdir()
    assert not prefix.ready(tmp_path,'samereal_hold23')
    prefix.save(root,a,oa,sa,ba,[{'epoch':i+1} for i in range(10)])
    assert prefix.ready(tmp_path,'samereal_hold23') and not prefix.ready(tmp_path,'newneg_hold01')
    b,ob,sb,bb=worker()
    hist=prefix.restore(tmp_path/'newneg_hold23',b,ob,sb,bb)
    assert hist[-1]['epoch']==10 and sb.last_epoch==360 and len(gpu_states)==1
    np.testing.assert_equal(ba.rng.permutation(24),bb.rng.permutation(24))
    np.testing.assert_equal(ba.draws,bb.draws)
    step(a,oa,sa)
    step(b,ob,sb)
    torch.testing.assert_close(a.weight,b.weight,rtol=0,atol=0)


def test_known_or_virtual_negative_selection():
    from experiments.pamf_open_ground.calibration import floor_loss
    torch.manual_seed(12)
    x=torch.randn(120,160,requires_grad=True)
    def loss(m):return floor_loss(x,96,m,12,.4)[0]
    torch.testing.assert_close(loss('samereal'),loss('fixedreal'))
    torch.testing.assert_close(loss('splitneg'),(loss('oldneg')+loss('newneg'))/2)
    assert loss('samebase')==0 and loss('samereal')>=loss('splitneg')
    assert torch.autograd.grad(loss('oldneg'),x)[0][96:].norm()==0
    assert torch.autograd.grad(loss('newneg'),x)[0][96:].norm()>0


def test_unenrolled_head_known_correct_only_without_reference_packets():
    from experiments.pamf_open_ground import head
    train=np.broadcast_to(np.eye(4)[None,:,None,:]*6,(12,4,70,4)).copy()
    train[0,0,:,:]=[-1,100,0,0]
    t=head.fit(train)
    assert t['correct']==3290 and t['cutoffs']['logit']==6.
    x=np.zeros((15,6,20,4))
    x[:,[0,1,4,5]]=np.eye(4)[None,:,None,:]*6
    m=head.evaluate(x,[0,1,4,5],[2,3],t)['rx8']
    assert m['n_known']==240 and m['n_unseen']==120
    assert m['closed']==1 and m['unknown_p95']==0 and m['known_correct_p95']==1
    for info in m['scores'].values():
        assert info['A']==info['R']==info['auc']==info['oscr']==1.
    x[12:,2,:,3]=10.
    m=head.evaluate(x,[0,1,4,5],[2,3],t)['rx8']
    assert m['unknown_p95']==.5 and m['scores']['logit']['auc']==.5
    assert m['unknown_p95_by_tx']=={'2':1.,'3':0.}
    with pytest.raises(ValueError):
        head.fit(x)


def test_proxy_logits_priors_and_teacher_free_gradients():
    from experiments.pamf_open_ground import head
    y=torch.arange(4).repeat(24)
    logits=torch.zeros(120,4,requires_grad=True)
    flat,_=head.penalty(logits,y,'flathead')
    assert abs(flat.item())<1e-6
    peak,_=head.penalty(logits,y,'peakjoint')
    direct=torch.autograd.grad(peak,logits)[0]
    assert (direct[:96].gather(1,y[:,None])<0).all() and (direct[96:]>0).all()
    assert head.penalty(logits,y,'headbase')[0] is None
    assert head.penalty(logits,y,'headneg')[0] is None


def test_odds_protection_preserves_correct_label_and_caps_only_proxy():
    from experiments.pamf_open_ground import head
    torch.manual_seed(33)
    z=torch.randn(120,4,requires_grad=True)
    y=torch.arange(4).repeat(24)
    torch.testing.assert_close(head.log_odds(z[:96],y).sigmoid(),
                               z[:96].softmax(-1).gather(1,y[:,None]).ravel())
    def loss(mode):
        return head.penalty(z,y,mode)[0]
    torch.testing.assert_close(loss('oddsflat'),loss('flathead'))
    torch.testing.assert_close(loss('oddspair'),loss('oddsreal')+loss('oddsflat'))
    torch.testing.assert_close(loss('oddsboth'),loss('oddsreal')+loss('oddscap'))
    keep=torch.autograd.grad(loss('oddsreal'),z)[0]
    cap=torch.autograd.grad(loss('oddscap'),z)[0]
    assert keep[96:].norm()==0 and (keep[:96].gather(1,y[:,None])<0).all()
    assert cap[:96].norm()==0 and (cap[96:].gather(1,z[96:].argmax(1)[:,None])>0).all()


def test_reject_at_95_keeps_score_ties_and_excludes_wrong_knowns():
    from experiments.pamf_open_ground.head import reject_at_95
    known=np.array([-4.,0.,1.,1.]+[2.]*17)
    hit=known>=0.
    unknown=np.array([0.,.99,1.,1.2])
    assert reject_at_95(known,unknown,hit)==.5
    assert reject_at_95(known,unknown,known>10.) is None
    assert reject_at_95(known[:20],unknown,hit[:20])==0.


def test_feature_extrapolation_distinguishes_common_and_identity_shift():
    from experiments.pamf_open_ground.head import moved
    raw=torch.eye(160)[:4][None,:,None,:].expand(2,4,11,160).clone()
    raw[1]=raw[1,[1,0,3,2]]
    x=raw.reshape(-1,160).requires_grad_()
    torch.testing.assert_close(moved(x,True),x)
    z=moved(x,False)
    expected=torch.nn.functional.normalize(2*raw-raw.flip(0),dim=-1)
    torch.testing.assert_close(z,expected.reshape(-1,160))
    dx=torch.autograd.grad(z[0,0],x)[0]
    assert dx[0].norm()>0 and dx[1:].norm()==0
    with pytest.raises(ValueError):
        moved(x[:80],True)


def test_extrapolated_known_and_uniform_proxy_losses_are_separate():
    from experiments.pamf_open_ground.head import shifted_penalty
    raw=torch.randn(120,160,requires_grad=True)
    labels=torch.arange(4).repeat_interleave(12).repeat(2)
    classifier=torch.nn.Linear(160,4,bias=False)
    def loss(m):return shifted_penalty(classifier,raw,labels,m)[0]
    assert loss('driftbase') is None
    for m in ('driftmean','drifttx'):
        torch.testing.assert_close(loss(m+'flat'),loss(m)+loss('driftflat'))
        grad=torch.autograd.grad(loss(m),raw)[0]
        assert grad[:96].norm()>0 and grad[96:].norm()==0


def test_layer_relations_stop_side_gradients_and_separate_cross_pairs():
    from experiments.pamf_open_ground import relations
    torch.manual_seed(16)
    z=torch.randn(112,160,requires_grad=True)
    s=torch.randn(112,336,requires_grad=True)
    p=torch.randn(112,160,requires_grad=True)
    def run(m):return relations.penalty(z,s,p,88,m)[0]
    torch.testing.assert_close(run('layboth'),.5*(run('laysig')+run('laypa')))
    dz,ds,dp=torch.autograd.grad(run('layboth'),(z,s,p),allow_unused=True)
    assert ds is dp is None and dz.norm()>0
    dz=torch.autograd.grad(run('layproxy'),z)[0]
    assert dz[:88].norm()==0 and dz[88:].norm()>0
    dz=torch.autograd.grad(run('laycross'),z)[0]
    assert dz[:88].norm()>0 and dz[88:].norm()>0
    for mode in ('layboth','laycross','layproxy'):
        assert abs(relations.penalty(z,z,z,88,mode)[0].item())<1e-5


def test_relation_readout_preserves_per_record_cost_and_scatter_weights():
    from experiments.pamf_open_ground import relations
    torch.manual_seed(181)
    parts=torch.randn(3360,sum(model.WIDTHS))
    parts[:,320]+=18.
    z=torch.randn(3360,160)
    state=relations.fit(parts,z)
    weights=np.array(state['weights']['duo_mix'])
    scatter=np.array(state['scatter'])
    proportions=weights*scatter
    np.testing.assert_allclose(proportions/proportions.sum(),[.75,.125,.125])
    encoded=relations.encode(parts[:32],z[:32],state)
    assert [a.shape[1] for a in encoded.values()]==[496,320,656,656]
    for k,vec in encoded.items():
        np.testing.assert_allclose(np.linalg.norm(vec,axis=1),1.,atol=2e-6)
        np.testing.assert_allclose(relations.encode(parts[:1],z[:1],state)[k],vec[:1],atol=1e-6)
    with pytest.raises(ValueError):
        relations.fit(parts[:20],z[:20])


def test_domain_dispersion_uses_only_real_identities_and_paired_cells():
    from experiments.pamf_open_ground.relations import dispersion,relative_drift
    x=torch.eye(160)[:4][None,:,None,:].expand(2,4,12,160).clone()
    assert relative_drift(x.reshape(-1,160),96).item()==0.
    x[1,:,:,6]=.8
    z=torch.cat([x.reshape(-1,160),torch.randn(24,160)]).requires_grad_()
    s=torch.randn(120,336,requires_grad=True)
    p=torch.randn(120,160,requires_grad=True)
    loss,stats=dispersion(z,s,p,96,'varall')
    torch.testing.assert_close(loss,stats.mean())
    for g in torch.autograd.grad(loss,(z,s,p)):
        assert g[:96].norm()>0. and g[96:].norm()==0.
    assert relative_drift(z,96)>0.
    with pytest.raises(ValueError):
        dispersion(z,s,p.detach(),96,'varpa')


def test_variance_splits_total_only_using_allowed_labeled_grid():
    from experiments.pamf_open_ground import relations
    torch.manual_seed(33)
    parts=torch.randn(3360,sum(model.WIDTHS))
    z=torch.randn(3360,160)
    state=relations.fit(parts,z,weighted=True)
    np.testing.assert_allclose(np.array(state['variance']).sum(1),state['scatter'],atol=1.e-9)
    for k in relations.WEIGHTED:
        assert sum(state['weights'][k])==pytest.approx(1.)
        assert relations.encode(parts[:1],z[:1],state)[k].shape==(1,656)


def test_direction_decomposition_recovers_original_ratio():
    from experiments.pamf_open_ground import directions,relations
    x=torch.randn(120,160,requires_grad=True)
    common,specific,total=directions.components(x,96)
    torch.testing.assert_close(common.expm1()+specific.expm1(),total.expm1())
    torch.testing.assert_close(total,relations.relative_drift(x,96))
    dx=torch.autograd.grad(total,x)[0]
    assert dx[:96].norm()>0 and dx[96:].norm()==0
    base=torch.eye(160)[:4][None,:,None,:].expand(2,4,12,160).clone()
    base[0,:,:,66]=1.
    base[1,:,:,66]=-1.
    a,b,_=directions.components(torch.cat([base.reshape(-1,160),x[96:]]),96)
    assert a>.01 and b<1e-8


def test_soft_removal_excludes_training_tx_contrasts_before_normalization():
    from experiments.pamf_open_ground import directions
    torch.manual_seed(111)
    x=torch.nn.functional.normalize(torch.randn(3360,160),dim=-1)
    info=directions.fit_block(x)
    tx=x.double().reshape(12,4,70,-1).mean((0,2))
    q,gain=info['keep']
    weighted=(tx-tx.mean(0))@q.double().T*gain.double()
    assert weighted.abs().max()<1e-7 and gain.max()<=1
    pred=directions.apply(x[:25],info,'keep')
    torch.testing.assert_close(pred[:1],directions.apply(x[:1],info,'keep'))
    torch.testing.assert_close(pred.norm(dim=-1),torch.ones(25))
    with pytest.raises(ValueError):
        directions.fit_block(x[:24])


def test_original_baseline_reuses_only_the_sixclass_unchanged_native_predictions():
    from experiments.pamf_open_ground.original import check_reuse,ROWS,SCENES
    a=dict(row='tangent_full',seed=source.SEED,base=source.SOURCE_RUN,trained=list(range(6)),held=[],
           frozen_backbone_classes=6,base_updates=0,target_reads=0,thresholds=dict(native=.94))
    b=dict(row='tangent_full',validation_updates=0,default_logit_max_change=0.,
           views=[[s,27000 if s=='clean' else 1800] for s in SCENES])
    assert len(set(ROWS))==8
    check_reuse(a,b,.94)
    for spec in (dict(held=[0,1]),dict(base_updates=1),dict(seed=source.SEED+1),dict(frozen_backbone_classes=4)):
        with pytest.raises(ValueError):
            check_reuse(dict(a,**spec),b,.94)
    with pytest.raises(ValueError):
        check_reuse(a,dict(b,default_logit_max_change=1.),.94)
    with pytest.raises(ValueError):
        check_reuse(a,b,.83)


def test_e50_reference_folds_do_not_match_same_receiver_or_date():
    from experiments.pamf_open_ground import reinforce as tail
    rx=torch.tensor([1,3,4,6,8]).repeat_interleave(3)
    day=torch.tensor([1,2,3]).repeat(5)
    ix=tail.reference_indices(rx,day)
    assert ix.shape==(15,8) and (rx[ix]!=rx[:,None]).all() and (day[ix]!=day[:,None]).all()
    with pytest.raises(ValueError):
        tail.reference_indices(torch.tensor([0]),torch.tensor([1]))
    with pytest.raises(ValueError):
        tail.centers(torch.randn(3360,160))


def test_e50_objective_has_detached_six_class_support_and_separate_gradients():
    from experiments.pamf_open_ground import reinforce as tail
    y=torch.arange(6)
    refs=torch.eye(160)[:6].expand(6,8,6,160)
    clean=torch.eye(160)[:6].clone().requires_grad_()
    moved=torch.randn(6,160,requires_grad=True)
    a=tail.match(clean,y,refs,.95)
    b=tail.match(moved,y,refs,.95)
    assert a[2][2]==1. and a[2][1]==0.
    grad=torch.autograd.grad(b[0],moved)[0]
    assert grad.isfinite().all() and grad.norm()>0
    with pytest.raises(ValueError):
        tail.match(moved,y,refs.requires_grad_(),.95)


def test_e50_training_source_and_two_target_populations_are_fixed():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import reinforce as tail
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_35.json').read_text())
    tail.validate(cfg)
    for k,v in [('source_run','other'),('virtual_seed',2026122935),('epoch_offset',0),('steps',0),('target_counts',[42000]),('model_seed',2026092708)]:
        with pytest.raises(ValueError):
            tail.validate(dict(cfg,**{k:v}))


def test_tail_keeps_activated_hooked_trainer_before_inference_fallback(monkeypatch,tmp_path):
    import sys,types,experiments
    def activate(rt):
        experiments.__path__=['hooked_training_path',str(tmp_path/'experiments')]
    def load_reader(*args):
        assert experiments.__path__[0]=='hooked_training_path'
        raise RuntimeError('training priority verified')
    monkeypatch.setattr(experiments,'__path__',list(experiments.__path__))
    monkeypatch.setitem(sys.modules,'experiments.pamf_repl_view_shuffle.runner',
                        types.SimpleNamespace(activate=activate))
    monkeypatch.setitem(sys.modules,'experiments.pamf_repl_view_shuffle.source',
                        types.SimpleNamespace(load_reader=load_reader))
    monkeypatch.setattr(source,'read',lambda p:{})
    monkeypatch.setattr(source,'validate_done',lambda *a:{'code_commit':source.RECIPE})
    with pytest.raises(RuntimeError,match='priority verified'):
        source.frozen(dict(phase1_release=str(tmp_path),PAMF_sources={str(source.SEED):str(tmp_path)},
                           PAMF_definition=str(tmp_path)),{},'cpu',training_runtime=True)


def test_continuation_uses_native_tensor_reader_without_auxiliary_outputs():
    from experiments.pamf_open_ground.reinforce import native_features
    class Reader:
        def features(self,x):return x[:,0,:160]
        def classify_features(self,z):return z[:,:6]
    x=np.random.default_rng(8).standard_normal((131,2,256)).astype('f')
    z,p=native_features(Reader(),x,'cpu')
    np.testing.assert_array_equal(z.numpy(),x[:,0,:160])
    np.testing.assert_array_equal(p.numpy(),x[:,0,:6])
    x[129]=float('nan')
    with pytest.raises(ValueError):
        native_features(Reader(),x,'cpu')


def test_pgt2_is_frozen_original_window_diagnostic_only():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import pgt2
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_33.json').read_text())
    pgt2.validate(cfg)
    for key,value in [('role','U_s'),('epochs',1),('window','crop24'),('diagnostic_only',False)]:
        with pytest.raises(ValueError):
            pgt2.validate(dict(cfg,**{key:value}))
    meta=dict(side='wisig',key='PGT2',center='C0',parent_key='LCF1',recipe=pgt2.RECIPE,
              packets=4800,source_observations=62400,steps=4800,parameters=559019,
              U_label_reads=0,target_reads=0,f_updated=False)
    pgt2.check_export(meta)
    for key,value in [('recipe',['PGD0',1.04,1.,2.25,.5]),('side','lora'),('target_reads',1)]:
        with pytest.raises(ValueError):
            pgt2.check_export(dict(meta,**{key:value}))


def test_pgt2_packet_conversion_keeps_native_phase_and_amplitude():
    from experiments.pamf_open_ground.pgt2 import recover
    x=torch.randn(3,2,256)*3.
    torch.testing.assert_close(recover(lambda z:1j*z,x),torch.stack([-x[:,1],x[:,0]],1))
    for network in (lambda z:z[:,:255],lambda z:z*float('nan'),lambda z:z.real):
        with pytest.raises(ValueError):
            recover(network,x)


def test_virtual_devices_reenter_the_library_on_another_receiver():
    from experiments.pamf_open_ground.synthetic import TRAIN,HELD,schedule,hardware,BASIS,X,rms
    plan=schedule(TRAIN,111)
    assert len(plan)==666 and set(s for _,_,s,_,_ in plan)==set(range(6))
    for a,b,_,k,u in plan:
        assert a!=b and len(set(k)|set(u))==12
        np.testing.assert_array_equal(abs(k-u),np.full(6,18))
    for j in (3,4):
        np.testing.assert_array_equal(np.bincount(np.concatenate([r[j] for r in plan])),np.full(36,111))
    for axis in ('mirror','blend'):
        c=hardware(np.random.default_rng(TRAIN),axis)
        np.testing.assert_allclose(rms((c[:18]-c[18:])@BASIS)/rms(X),.04)
        assert not np.any(np.all(c==hardware(np.random.default_rng(HELD),axis),axis=1))


def test_virtual_open_gradient_competes_with_unknown_and_incorrect_registered():
    from experiments.pamf_open_ground.synthetic import episodic
    from experiments.pamf_open_ground.reinforce import objective
    x=torch.eye(160)
    z=torch.cat((x[:6].repeat_interleave(5,0),x[:6],x[6:12])).requires_grad_()
    ok,_=episodic(z)
    false_accept,_=episodic(torch.cat((z[:36],x[:6])))
    wrong,_=episodic(torch.cat((z[:30],z[30:36].roll(1,0),z[36:])))
    assert false_accept>ok and wrong>ok
    mixed=torch.randn(42,160,requires_grad=True)
    v,_=episodic(mixed)
    loss=objective('vsmall',v,v)
    dz,=torch.autograd.grad(loss,mixed)
    assert all(a.norm()>0 for a in (dz[:30],dz[30:36],dz[36:]))
    torch.testing.assert_close(loss,.0025*v+objective('weakpull',v,None))
    with pytest.raises(ValueError):
        objective('vratio',None,v)


def test_virtual_bank_holdout_eval_and_shuffled_pairing():
    from experiments.pamf_open_ground.synthetic import Episodes,score_features
    bank=Episodes.__new__(Episodes)
    bank.plan=[(3,1,5,np.arange(6),np.arange(18,24))]
    bank.samples=torch.arange(6*36*11).reshape(6,36,11,1,1).expand(6,36,11,2,256)
    bank.shuffle=None
    before=bank.batch(0)
    bank.shuffle=np.arange(11,-1,-1)[None]
    after=bank.batch(0)
    torch.testing.assert_close(before[:30],after[:30])
    torch.testing.assert_close(before[30:],after[30:].flip(0))
    probe=np.broadcast_to(np.eye(160)[None,:36,None,:],(6,36,11,160))
    scores=score_features(probe,.95)
    assert scores['episodes']==180 and scores['auc']==scores['R']==scores['A']==scores['oscr']==1.


def test_ratio_does_not_reward_common_contraction():
    from experiments.pamf_open_ground.synthetic import competition
    g=torch.tensor([.78,.91],dtype=torch.float64,requires_grad=True)
    b=torch.tensor([.85,.95],dtype=torch.float64,requires_grad=True)
    cost=competition(g,b,True)
    torch.testing.assert_close(cost,competition(1-.06*(1-g),1-.06*(1-b),True))
    assert competition(1-.06*(1-g),1-.06*(1-b),False)<competition(g,b,False)
    x,y=torch.autograd.grad(cost,(g,b))
    assert (x<0).all() and (y>0).all()
    assert torch.isfinite(competition(torch.ones(1),torch.ones(1),True))


def test_paired_rows_keep_seed_through_prediction_and_scoring(monkeypatch,tmp_path):
    from experiments.pamf_open_ground import reinforce as tail
    result=[]
    def fake_read(path):
        key=path.stem.split('__')[-1]
        result.append(key)
        return dict(run_id=tail.SOURCE_RUN,row_id=key,model_seed=int(key[-10:]),
                    view_comparison=dict(view_count=3),readouts=['raw'],classes=list(tail.OLD),
                    tests={'cross_rx':{},'cross_both':{}})
    monkeypatch.setattr(tail,'read',fake_read)
    for row in tail.ROWS:
        seed=2026092701 if row.startswith('v') else 2026092700+int(row[-2:])
        for stage in ['predict','score']:
            actual=tail.config(tmp_path,tmp_path/row,row,stage)
            assert actual['model_seed']==seed and actual['row_id']==row
            assert result[-1]==f'main_split-repl-shuffled_time-3view-s{seed}'
    assert tail.method('repl02')=='repl' and tail.method('weakpull03')=='weakpull'
    with pytest.raises(ValueError):
        tail.method('repl01')


def test_difference_loss_uses_hardware_direction_and_probe_sign():
    from experiments.pamf_open_ground.synthetic import difference_loss
    profiles=torch.eye(160)[:12]
    left=profiles.repeat_interleave(5,0)
    loss,stats=difference_loss(torch.cat((left,profiles)))
    assert loss.abs()<1.e-6 and stats[3]==1
    right=profiles.clone()
    right[:3]=profiles[6:9]
    right[6:9]=profiles[:3]
    flip,_=difference_loss(torch.cat((left,right)))
    torch.testing.assert_close(flip,torch.tensor(1.))
    x=torch.randn(72,160,requires_grad=True)
    grad,=torch.autograd.grad(difference_loss(x)[0],x)
    assert grad.isfinite().all() and all(t.norm()>0 for t in (grad[:30],grad[30:60],grad[60:66],grad[66:]))


def test_direction_matching_is_only_within_training_families(monkeypatch):
    from experiments.pamf_open_ground import synthetic as synth
    from pathlib import Path
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'code'))
    with pytest.raises(ValueError):
        synth.synthesize(synth.HELD,'blend',False,paired=True)
    def check(x,env):
        for t in env[1:]:
            np.testing.assert_array_equal(t[:198],t[198:])
        assert not np.array_equal(x[:198],x[198:])
        raise RuntimeError('matched only within each pair')
    monkeypatch.setattr(synth,'channel',check)
    with pytest.raises(RuntimeError,match='matched only'):
        synth.synthesize(synth.TRAIN,'blend',True,paired=True)


def test_delta_arms_are_seed_one_and_swap_queries_only():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import synthetic as s,reinforce as r
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_36.json').read_text())
    r.validate(cfg)
    assert all(r.method(row)==row and r.ROW_SEEDS[row]==2026092701 for row in cfg['rows'])
    with pytest.raises(ValueError):
        r.validate(dict(cfg,virtual_weight=.05))
    bank=s.DifferenceEpisodes.__new__(s.DifferenceEpisodes)
    bank.plan=s.schedule(s.TRAIN,1)
    bank.samples=torch.arange(6*36*11).reshape(6,36,11,1,1).expand(6,36,11,2,256)
    bank.flip=False
    ref=bank.batch(0)
    bank.flip=True
    bank.swap=[np.array([0,3,4])]
    swapped=bank.batch(0)
    torch.testing.assert_close(ref[:60],swapped[:60])
    assert (ref[:,0,0]!=swapped[:,0,0]).sum()==6
    torch.testing.assert_close(ref[60],swapped[66])


def test_energy_gradient_ablation_tracks_numerator_and_denominator():
    from experiments.pamf_open_ground.synthetic import energy_ratio,energy_loss
    d=torch.tensor([.12,.6],requires_grad=True)
    s=torch.tensor([.006,.01],requires_grad=True)
    logs=[]
    for mode in ['eratio','esignal','enoise']:
        loss=energy_ratio(d,s,mode)
        logs.append(loss.item())
        a,b=torch.autograd.grad(loss,(d,s),allow_unused=True)
        if mode=='esignal':
            assert a is None
        else:
            assert (a>0).all()
        if mode=='enoise':
            assert b is None
        else:
            assert (b<0).all()
    assert len(set(logs))==1
    profiles=torch.eye(160)[:12]
    clean=torch.cat((profiles.repeat_interleave(5,0),profiles))
    assert energy_loss(clean,'eratio')[0].item()==0.
    z=torch.randn(72,160,requires_grad=True)
    grad,=torch.autograd.grad(energy_loss(z,'ejoint')[0],z)
    assert grad.isfinite().all() and (grad.norm(dim=1)>0).all()


def test_energy_new_radio_seeds_never_reuse_development_or_training():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r,synthetic as s
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_37.json').read_text())
    r.validate(cfg)
    assert len(set([s.TRAIN,s.HELD,*cfg['fresh']]))==5
    assert all(r.method(m)==m for m in cfg['rows'])
    with pytest.raises(ValueError):
        r.validate(dict(cfg,fresh=[s.HELD]+s.FRESH[1:]))
    with pytest.raises(ValueError):
        r.validate(dict(cfg,energy_weights=dict(s.ENERGY_WEIGHTS,ehigh=.005)))


def test_boundary_bank_exposes_only_labeled_iq_with_disjoint_training_views(monkeypatch):
    from experiments.pamf_open_ground import boundary as bd
    calls=[]
    def simulate(x,idx,rx,day,ids,scene,*,training_seed):
        calls.append((idx,training_seed,scene))
        return np.broadcast_to(idx[:,None,None],(len(idx),2,256)).astype('f')
    monkeypatch.setattr(bd,'simulate',simulate)
    order=np.arange(6300).reshape(15,6,70)
    bank=bd.real_bank(np.zeros(6300),order,None,None,np.arange(6300))
    assert bank.shape==(6,15,6,2,5,2,256)
    assert len(calls)==6 and len(np.unique(np.concatenate([c[0] for c in calls])))==5400
    assert all(c[1]==bd.RADIO_SEED for c in calls)
    ep=bd.BoundaryEpisodes.__new__(bd.BoundaryEpisodes)
    ep.plan=bd.plan()
    ep.real=torch.from_numpy(bank)
    ep.virtual=None
    assert len(ep.plan)==666 and np.all(np.bincount([v[0] for v in ep.plan])==111)
    for i,(s,a,b,g,h,p) in enumerate(ep.plan):
        assert a//3!=b//3 and a%3!=b%3
        samples=ep.batch(i)[:,0,0].long()
        assert (samples[:30]//420==a).all() and (samples[30:]//420==b).all()
        assert torch.equal((samples//70)%6,torch.cat((torch.arange(6).repeat_interleave(5),torch.arange(6).repeat_interleave(3))))
    with pytest.raises(ValueError):
        bd.real_bank(np.zeros(27000),np.arange(27000).reshape(15,6,300),None,None,np.arange(27000))


def test_boundary_excludes_own_center_and_suppresses_virtual_intrusion():
    from experiments.pamf_open_ground import boundary as bd
    eye=torch.eye(160)
    z=torch.cat((eye[:6].repeat_interleave(5,0),eye[:6].repeat_interleave(3,0)))
    g,b=bd.scores(z)
    assert g.shape==b.shape==(6,3) and (g==1).all() and (b==0).all()
    virtual=torch.cat((eye[:12].repeat_interleave(5,0),eye[:12]))
    good,h=bd.boundary_loss(torch.cat((z,virtual)),'bonly',.95)
    virtual[-6:]=eye[:6]
    bad,k=bd.boundary_loss(torch.cat((z,virtual)),'bonly',.95)
    assert good<bad and h[3]==0 and k[3]==1
    pairs=torch.randn(120,160,requires_grad=True)
    loss,stats=bd.boundary_loss(pairs,'bguard',.95)
    grad,=torch.autograd.grad(loss,pairs)
    assert all(x.isfinite().all() and x.norm()>0 for x in [grad[:30],grad[30:48],grad[48:108],grad[108:]])
    torch.testing.assert_close(loss,torch.tensor(bd.WEIGHTS['bguard'])@stats[4:8])


def test_boundary_training_never_borrows_validation_rng_or_queries():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_38.json').read_text())
    r.validate(cfg)
    assert all(r.method(m)==m and r.ROW_SEEDS[m]==r.SEED for m in cfg['rows'])
    for key,value in [('real_seed',2026122901),('scale',1.),('target_counts',[126000])]:
        with pytest.raises(ValueError):
            r.validate(dict(cfg,**{key:value}))


def test_frozen_guard_only_protects_previously_correct_accepts():
    from experiments.pamf_open_ground import protection as p
    eye=torch.eye(160)
    base=torch.cat([eye[:6].repeat_interleave(5,0),eye[:12]])
    score=p.guard(base,base,.95)
    assert score[0]==score[1]==0 and score[3]==1.
    moved=base.clone()
    moved[30:36]=eye[6:12]
    moved[36:]=eye[:6]
    h=p.guard(moved,base,.95)
    assert h[0]>0 and h[1]>0 and h[4]==1.
    assert p.guard(moved,moved,.95)[1]==0
    with pytest.raises(ValueError):
        p.guard(moved,base.requires_grad_(),.95)


def test_teacher_and_student_see_the_same_episode_order_after_swapping_roles():
    from experiments.pamf_open_ground import protection as p
    episodes=p.ProtectedEpisodes.__new__(p.ProtectedEpisodes)
    episodes.plan=p.schedule(p.REFERENCE_SEED,1)
    source=torch.arange(6*36*11).reshape(6,36,11,1)
    episodes.swaps=None
    a=episodes.pack(source,0)
    episodes.swaps=[np.array([0,2,4])]
    b=episodes.pack(source,0)
    c=episodes.pack(source.expand(6,36,11,2),0)
    assert a.shape==b.shape==(42,1)
    torch.testing.assert_close(b,c[:,:1])
    torch.testing.assert_close(a[:30],b[:30])
    assert (a!=b).sum()==6


def test_all_score_guard_arms_use_their_declared_packets():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import reinforce as r,protection as p
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_39.json').read_text())
    r.validate(cfg)
    assert p.REFERENCE_SEED not in [r.TRAIN,r.HELD,*r.FRESH]
    for m,(we,wo,wk) in p.WEIGHTS.items():
        assert r.method(m)==m
        z=torch.randn(48+72*int(we>0)+42*int(wo>0),160,requires_grad=True)
        extra,stats=p.loss(z,torch.randn(42,160) if wo else None,m,.95)
        torch.testing.assert_close(extra,torch.tensor([.005,.015,we,wo,wk])@stats[6:11])
        grad,=torch.autograd.grad(extra,z)
        assert grad.isfinite().all() and grad[:48].norm()>0
    with pytest.raises(ValueError):
        r.validate(dict(cfg,reference_seed=r.HELD))


def test_same_record_reference_indexes_stay_with_the_exact_labeled_packet():
    from experiments.pamf_open_ground import boundary as b,clean_geometry as c
    z=torch.arange(6300).reshape(6300,1).expand(-1,160).float()
    clean=c.real_reference(z)
    order=np.arange(6300).reshape(15,6,70)
    synthetic=torch.tensor(np.stack([order[:,:,pos].reshape(15,6,2,5) for pos in b.slots()]))
    for step in b.plan()[::37]:
        torch.testing.assert_close(b.pack(clean,step)[:,0],b.pack(synthetic,step).float())
    with pytest.raises(ValueError):
        c.real_reference(z.requires_grad_())


def test_clean_distillation_pairing_and_impostor_controls():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import reinforce as r,clean_geometry as c
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_40.json').read_text())
    r.validate(cfg)
    with pytest.raises(ValueError):
        r.validate(dict(cfg,teacher='new_student'))
    target=torch.randn(42,160)
    assert c.imitate(target,target,True)[0].abs()<1.e-8
    for m in ('tnear','tperm'):
        moved=c.reorder(target,m)
        torch.testing.assert_close(target[:30],moved[:30])
        assert c.imitate(target,moved,True)[0]>0
    for m,w in c.WEIGHTS.items():
        n=48 if m=='treal' else 90
        inp=torch.randn(n,160,requires_grad=True)
        loss,stats=c.loss(inp,torch.randn_like(inp),m,.95)
        torch.testing.assert_close(loss,torch.tensor([.005,.015]+w)@stats[3:9])
        dz,=torch.autograd.grad(loss,inp)
        assert dz.isfinite().all() and dz[:48].norm()>0
        if n>48:
            assert dz[78:].norm()>0


def test_virtual_counterfactual_is_saved_before_channel_processing(monkeypatch):
    from pathlib import Path
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'code'))
    from experiments.pamf_open_ground import synthetic as s
    from leo_practical import channel,residual
    monkeypatch.setattr(channel,'receiver_for_session',lambda *args:None)
    monkeypatch.setattr(channel,'normalize_input',lambda z:(z,None))
    class Mock:
        def __init__(self,*args):pass
        def process(self,z):return 1j*z,None
    monkeypatch.setattr(residual,'ResidualChannel',Mock)
    noisy,clean=s.synthesize(s.HELD,'blend',True,return_clean=True)
    np.testing.assert_array_equal(noisy[:,:,:5],clean[:,:,:5])
    np.testing.assert_array_equal(noisy[:,:,5:,0],-clean[:,:,5:,1])
    np.testing.assert_array_equal(noisy[:,:,5:,1],clean[:,:,5:,0])


def test_short_field_gains_and_phase_are_removed():
    from experiments.pamf_open_ground import field_teacher as f
    rng=np.random.default_rng(42)
    x=rng.normal(size=(3,2,256)).astype('f')
    rotated=np.stack((-x[:,1],x[:,0]),axis=1)*2.
    np.testing.assert_allclose(f.short_field(x),f.short_field(rotated),atol=1.e-5)
    assert f.short_field(x).shape==(3,24)


def test_short_field_pooling_excludes_probe_rx_and_swaps_only_the_teacher():
    from experiments.pamf_open_ground import field_teacher as f
    for a in range(6):
        for b in range(6):
            if a==b:continue
            left,right=f.partition(a,b)
            assert a in left and b in right and len(left)==len(right)==3
            assert sorted(left+right)==list(range(6))
    z=torch.randn(6,36,11,24)
    episode=f.synthetic.schedule(f.REFERENCE_SEED,1)[0]
    m=f.field_scores(z,episode,'spool')
    assert m.shape==(12,6)
    torch.testing.assert_close(f.field_scores(z,episode,'snear'),m.roll(6,0))
    torch.testing.assert_close(f.field_scores(z,episode,'spermute'),m.reshape(2,6,6).roll(1,1).reshape(12,6))
    assert not torch.allclose(m,f.field_scores(z,episode,'ssingle'))


def test_short_field_query_gradients_and_negative_controls():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r,field_teacher as f
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_41.json').read_text())
    r.validate(cfg)
    y=torch.randn(12,6)
    torch.testing.assert_close(f.agreement(y*2+3,y),torch.tensor(1.))
    for m in f.ROWS:
        x=torch.randn(90,160,requires_grad=True)
        loss,stats=f.loss(x,y,m,.95)
        torch.testing.assert_close(loss,.005*stats[3]+.015*stats[4]+f.WEIGHTS[m]*stats[8])
        dx,=torch.autograd.grad(loss,x)
        assert dx.isfinite().all() and dx[:48].norm()>0 and dx[78:84].norm()>0 and dx[84:].norm()>0
    with pytest.raises(ValueError):
        r.validate(dict(cfg,reference_seed=r.HELD))


def test_six_class_head_projection_and_exact_sequence_residual():
    from experiments.pamf_open_ground import branch_audit as b
    q=b.head_basis(torch.randn(6,160))
    x=torch.randn(7,160)
    add=torch.randn_like(x)*.01
    parts=torch.randn(7,sum(b.WIDTHS))
    out=b.decompose(parts,x,torch.randn(7,48,16),add,q)
    torch.testing.assert_close(out['before_sig']+add,x)
    torch.testing.assert_close(out['head'].double()@q+out['residual'].double(),
                               torch.nn.functional.normalize(x.double(),dim=-1),atol=1.e-6,rtol=1.e-6)
    assert (out['residual'].double()@q.T).abs().max()<1.e-6
    torch.testing.assert_close(torch.cat([out[f'sig{i}'] for i in (1,2,3)],1),out['sig'])
    with pytest.raises(ValueError):
        b.head_basis(torch.randn(4,160))


def test_layer_audit_preserves_e50_registration_and_tie_rule():
    from experiments.pamf_open_ground import branch_audit as b,synthetic as s
    for seed in s.FRESH[:1]:
        z=np.random.default_rng(seed).standard_normal((6,36,11,160))
        ref=s.score_features(z,.91,seed)
        now=b.score_radio(z,seed,.91,False)
        for key in ['auc','oscr','ccr10','R','A','closed6']:
            assert now[key]==pytest.approx(ref[key],abs=1.e-12)
        for pooled in (True,False):
            ties=b.score_radio(np.ones((6,36,11,6)),seed,.91,pooled)
            assert ties['auc']==ties['pair']==.5 and ties['closed6']==pytest.approx(1/6)
            assert ties['oscr']==pytest.approx(1/12)


def test_layer_audit_has_no_training_or_target_role():
    from experiments.pamf_open_ground import branch_audit as b
    import json
    from pathlib import Path
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_42.json').read_text())
    b.validate(cfg)
    for key,value in [('role','U_s'),('steps',1),('simulations',[2026122934]),('fields',['native'])]:
        with pytest.raises(ValueError):
            b.validate(dict(cfg,**{key:value}))


def test_open_reference_preserves_class_angles_and_native_gradients():
    from experiments.pamf_open_ground import reference_open as r
    with torch.random.fork_rng():
        torch.manual_seed(58)
        w=torch.randn(6,160,requires_grad=True)
        z=torch.randn(36,160,requires_grad=True)
        physical=torch.randn_like(z,requires_grad=True)
        q=r.basis(w)
        assert not q.requires_grad
        for amount in [.0025,.01,.04,.10]:
            y=r.inject(z,physical,q,amount)
            x=torch.nn.functional.normalize(z,dim=-1)
            torch.testing.assert_close(y.norm(dim=-1),torch.ones(36))
            torch.testing.assert_close(y@w.T,(1-amount)**.5*(x@w.T),atol=1.e-5,rtol=1.e-5)
            torch.testing.assert_close((y*x).sum(1),torch.full((36,),(1-amount)**.5))
            dz,dp=torch.autograd.grad(y[:,0].sum(),(z,physical))
            assert dz.isfinite().all() and dp.isfinite().all() and dz.norm()>0 and dp.norm()>0


def test_open_reference_only_uses_one_response_and_removes_hook():
    from experiments.pamf_open_ground.reference_open import capture
    class Reader:
        response_projection=torch.nn.Linear(160,160)
        def features(self,x):
            return x+.04*self.response_projection(x)
    r=Reader()
    x=torch.randn(12,160)
    q=torch.eye(160)[:,:6]
    z,y=capture(r,x,.01,q)
    torch.testing.assert_close(r.features(x),z)
    assert y.shape==z.shape and not r.response_projection._forward_hooks


def test_reference_plan_rejects_mixing_classifier_and_open_roles():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_43.json').read_text())
    r.validate(cfg)
    assert all(r.method(m)==m for m in cfg['rows'])
    for k in ['classification_output','open_output']:
        with pytest.raises(ValueError):
            r.validate(dict(cfg,**{k:'wrong'}))


def test_e75_checkpoint_contract_and_per_row_method():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import reinforce as r
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_44.json').read_text())
    r.validate(cfg)
    for row,m in cfg['methods'].items():
        assert r.method(row)==m and r.duration(row)==25 and r.duration(row)*222==5550
        assert r.parent_name(row)=='main_split-repl-shuffled_time-3view-s2026092701'
    for key,value in [('steps',666),('epochs',3),('total_epochs',53),('step_offset',11766)]:
        with pytest.raises(ValueError):
            r.validate(dict(cfg,**{key:value}))


def test_e75_long_episodes_are_balanced_and_reach_the_final_update():
    from experiments.pamf_open_ground import boundary,synthetic,protection
    real=boundary.plan(5550)
    virtual=synthetic.schedule(protection.REFERENCE_SEED,925)
    assert len(real)==len(virtual)==5550
    np.testing.assert_array_equal(np.bincount([a[0] for a in real]),np.full(6,925))
    np.testing.assert_array_equal(np.bincount([a[2] for a in virtual]),np.full(6,925))
    assert all(s[1]//3!=s[2]//3 and s[1]%3!=s[2]%3 for s in real)
    for left,right in zip(real,boundary.plan()):
        assert left[:5]==right[:5] and np.array_equal(left[5],right[5])
    assert real[666][:5]!=real[0][:5] and virtual[666][:3]!=virtual[0][:3]
    for col in (3,4):
        np.testing.assert_array_equal(np.bincount(np.concatenate([item[col] for item in virtual])),np.full(36,925))


def test_e75_end_to_end_nested_sampler_plan(monkeypatch):
    from experiments.pamf_open_ground import boundary as b,synthetic as s,field_teacher as f,reference_open as ro
    monkeypatch.setattr(torch.Tensor,'cuda',lambda self:self)
    monkeypatch.setattr(b,'real_bank',lambda:np.zeros((6,15,6,2,5,2,256),'f'))
    q=np.ones((6,36,11,2,256),'f')
    monkeypatch.setattr(s,'synthesize',lambda *args,**kwargs:(q,q))
    monkeypatch.setattr(f,'short_field',lambda x:np.ones((6,36,11,24),'f'))
    for row in ['r025','r100','rbare','rnear','rstrong']:
        e=ro.OpenEpisodes(row,(),5550)
        for i in (665,666,5549):
            packet=e.base.batch(i)
            assert packet.shape==(48,2,256) if row=='rbare' else packet[0].shape==(90,2,256)


def test_e75_guard_penalizes_unknown_and_protects_correct_members():
    from experiments.pamf_open_ground import reference_open as ro
    x=torch.eye(160)
    ref=x[:6].repeat_interleave(5,0)
    good=torch.cat([ref,x[:12]])
    assert ro.guard_loss(good,.95,'keep05')[0]==0
    intruder=torch.cat([ref,x[:6],x[:6]])
    assert ro.guard_loss(intruder,.95,'keep05')[0]>0
    assert ro.guard_loss(good,.95,'flip20')[0]>0
    drift=torch.cat([ref,.8*x[:6]+.6*x[6:12],x[6:12]])
    assert ro.guard_loss(drift,.95,'guard20')[0]==0
    assert ro.guard_loss(drift,.95,'keep05')[0]>0


def test_timed_guard_budget_and_original_e50_start():
    from experiments.pamf_open_ground import reinforce as r
    from pathlib import Path
    import json
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_45.json').read_text())
    r.validate(cfg)
    for row in cfg['rows']:
        assert r.duration(row)==25 and r.method(row) in r.reference_open.GUARD and r.ROW_SEEDS[row]==r.SEED
    with pytest.raises(ValueError):
        r.validate(dict(cfg,stop_epoch_utc=0))


def test_protect_real_weight_and_timed_continuations():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import reinforce as r
    for n,rows in r.TIMED_ROWS.items():
        cfg=json.loads((Path(__file__).parents[1]/f'configs/pamf_transfer_{n}.json').read_text())
        r.validate(cfg)
        assert rows==cfg['rows']
        for row in rows:
            m=r.method(row)
            assert r.ROW_SEEDS[row]==r.SEED and r.duration(row)==25
            assert cfg['guard'][m]==r.reference_open.ALL_GUARDS[m]
        with pytest.raises(ValueError):
            r.validate(dict(cfg,guard={}))
    torch.manual_seed(3)
    z=torch.randn(90,160,requires_grad=True)
    teacher=torch.randn(12,6)
    old,h=r.field_teacher.loss(z,teacher,'shigh',.946)
    weight=r.reference_open.real_pull('p60b')
    new,_=r.field_teacher.loss(z,teacher,'shigh',.946,pull_weight=weight)
    assert (new-old).item()==pytest.approx(.003*h[3].item(),abs=1.e-6)
    grad,=torch.autograd.grad(new-old,z)
    assert grad[:48].abs().sum()>0 and grad[48:].abs().sum()==0


def test_repeated_e75_keeps_seed_matched_to_published_parent():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import reinforce as r
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_47.json').read_text())
    r.validate(cfg)
    assert len(cfg['rows'])==8
    for row in cfg['rows']:
        seed=cfg['row_seeds'][row]
        assert seed in (2026092702,2026092703) and r.duration(row)==25
        assert r.parent_name(row).endswith(f'-s{seed}')
        assert row==f'{r.method(row)}_s{seed}_e75'
    with pytest.raises(ValueError):
        r.validate(dict(cfg,row_seeds=dict.fromkeys(cfg['rows'],2026092701)))
    with pytest.raises(ValueError):
        r.validate(dict(cfg,steps=666))


def test_population_pairs_are_new_and_seed_matched():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import new_population as pop, synthetic
    root=Path(__file__).parents[1]/'configs'
    cfg=json.loads((root/'pamf_transfer_48.json').read_text())
    pop.validate(cfg)
    assert len(set(pop.POPULATIONS))==24
    assert not set(pop.POPULATIONS).intersection([synthetic.TRAIN,synthetic.HELD,2026122942,*synthetic.FRESH])
    for seed in pop.ROWS.values():
        for method in pop.METHODS[1:]:
            run,row=pop.resolve(method,seed)
            batch=json.loads((root/f'pamf_transfer_{run[-2:]}.json').read_text())
            assert batch['methods'][row]==method and batch['row_seeds'][row]==seed
    with pytest.raises(ValueError):
        pop.validate(dict(cfg,populations=synthetic.FRESH))
    with pytest.raises(ValueError):
        pop.validate(dict(cfg,steps=5550))
    with pytest.raises(ValueError):
        pop.resolve('p60a',2026092704)


def test_clean_reference_uses_identical_slots_and_noisy_queries():
    from experiments.pamf_open_ground import reference_audit as audit
    b=audit.boundary
    order=np.arange(6300).reshape(15,6,70)
    x=np.broadcast_to(np.arange(6300,dtype=np.float32)[:,None,None],(6300,2,256))
    clean=torch.utils.dlpack.from_dlpack(audit.clean_bank(x,order))
    shifted=clean+7000
    plan=b.plan(audit.STEPS)
    for i in (0,111,666,5549):
        normal=b.pack(shifted,plan[i])
        mixed=audit.clean_reference(shifted,clean,plan[i])
        assert torch.equal(mixed[:30],normal[:30]-7000)
        assert torch.equal(mixed[30:],normal[30:])
    with pytest.raises(ValueError):
        audit.clean_bank(x[:-1],order)


def test_reference_audit_paired_summary_and_role():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import reference_audit as audit
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_49.json').read_text())
    audit.validate(cfg)
    with pytest.raises(ValueError):
        audit.validate(dict(cfg,role='V'))
    with pytest.raises(ValueError):
        audit.validate(dict(cfg,steps=5550))
    plan=audit.boundary.plan(5550)
    perfect=torch.eye(6).reshape(1,1,6,1,1,6).expand(6,15,6,2,5,6)
    z=torch.stack((perfect,perfect.roll(1,dims=2)))
    rows=list(audit.summarize(z,plan,.95))
    assert len(rows)==12
    for r in rows:
        assert r['S']==r['first']==(1. if r['reference']=='same' else 0.)
        assert r['episodes']==925


def test_mixed_registration_balance_and_matched_episodes():
    from experiments.pamf_open_ground import mixed_reference as mix, boundary
    plan=boundary.plan(5550)
    scenes=np.asarray([v[0] for v in plan])
    previous=np.zeros(5550,dtype=bool)
    for count in range(6):
        mask=mix.clean_mask(plan,count)
        assert not np.any(previous&~mask)
        for s in range(6):
            assert (mask[scenes==s].reshape(-1,5).sum(1)==count).all()
        previous=mask
    for bad in (-1,6,1.5):
        with pytest.raises(ValueError):
            mix.clean_mask(plan,bad)
    with pytest.raises(ValueError):
        mix.clean_mask(plan[:666],2)


def test_open_episodes_route_mixed_real_support_only(monkeypatch):
    from types import SimpleNamespace
    from experiments.pamf_open_ground import reference_open as ro, mixed_reference as mix, boundary
    plan=boundary.plan(5550)
    clean=np.arange(5400,dtype=np.float32).reshape(6,15,6,2,5,1)
    noisy=torch.utils.dlpack.from_dlpack(clean)+10000
    monkeypatch.setattr(mix,'clean_bank',lambda *args:clean)
    class Fixture:
        def __init__(self,*args):
            self.base=SimpleNamespace(plan=plan,real=noisy,virtual=None)
            self.virtual=torch.full((42,1),-1.)
        def batch(self,i):
            return torch.cat([self.base.batch(i),self.virtual])
    monkeypatch.setattr(ro.field_teacher,'FieldEpisodes',Fixture)
    for row in ('p60b','p60c'):
        ep=ro.OpenEpisodes(row,(),5550,clean_fifths=2)
        mask=ep.base.base.mask
        for i in [int(np.flatnonzero(mask)[0]),int(np.flatnonzero(~mask)[0]),5549]:
            z=ep.base.batch(i)
            same=boundary.pack(noisy,plan[i])
            assert torch.equal(z[:30],same[:30]-(10000 if mask[i] else 0))
            assert torch.equal(z[30:48],same[30:])
            assert z.shape==(90,1) and (z[48:]==-1).all()


def test_outsider_volume_pairing_and_separate_mean():
    from experiments.pamf_open_ground import outsiders as o, boundary as b
    from experiments.pamf_open_ground import reinforce as r
    from pathlib import Path
    import json
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_50.json').read_text())
    r.validate(cfg)
    for row in cfg['rows']:
        assert r.duration(row)==25 and r.method(row)=='p60b'
    with pytest.raises(ValueError):
        r.validate(dict(cfg,exposure={}))
    plan=b.plan(5550)
    ids,donors=o.design(plan,1728,864)
    small,d=o.design(plan,1728,6)
    assert np.array_equal(ids[:,:6],small) and np.array_equal(donors[:,:6],d)
    assert len(np.unique(ids))==1728 and len(np.unique(ids[0]))==864
    assert np.bincount(ids[0]%6).tolist()==[144]*6
    few,fd=o.design(plan,36,432)
    assert np.array_equal(fd,donors[:,:432]) and len(np.unique(few))==36
    z=torch.eye(160)
    features=torch.cat([z[:6].repeat_interleave(5,0),z[:6].repeat_interleave(3,0),z[:42],.8*z[:6]+.6*z[6:12]])
    features.requires_grad_()
    loss,h=o.objective(features,.75,.006,0.)
    dense,_=o.objective(torch.cat([features[:90],features[90:].repeat(72,1)]),.75,.006,0.)
    assert torch.allclose(dense,loss) and h[1]==1
    loss.backward()
    assert features.grad[:90].abs().sum()==0 and features.grad[90:].norm()>0
    with pytest.raises(ValueError):
        o.design(plan,1728,865)


def test_outsider_physical_pool_and_normalization():
    from experiments.pamf_open_ground import outsiders as o, boundary as b
    rng=np.random.default_rng(2601)
    x=rng.standard_normal((6300,2,256),dtype=np.float32)
    order=np.arange(6300).reshape(15,6,70)
    noisy=torch.randn(6,15,6,2,5,2,256)
    plan=b.plan(5550)
    src=(x,order,None,None,range(6300))
    with pytest.raises(ValueError):
        o.OutsiderBank((x,order,None,None,range(27000)),noisy,plan,36,6)
    bank=o.OutsiderBank(src,noisy,plan,1728,432)
    assert bank.info['exposures']==2397600 and bank.info['unique_recipes']>63000
    for i in (0,5549):
        y=bank.batch(i)
        assert y.shape==(432,2,256) and torch.isfinite(y).all()
        assert torch.allclose(y.square().sum(1).mean(1),torch.ones(432),atol=1.e-5)


def test_gallery_real_swap_and_proxy_identities_are_paired():
    from experiments.pamf_open_ground import gallery_audit as a
    z=np.eye(160,dtype=np.float32)
    real=np.broadcast_to(z[:6][None,:,None],(15,6,20,160))
    ids=z[6:96].reshape(15,6,160)
    proxy=np.broadcast_to(ids[None,:,:,None],(15,15,6,6,160))
    result=a.gallery(real,proxy,.95)
    assert set(result)=={'real','reverse','mixed','proxy'}
    for r in result.values():
        assert r['A']==r['R']==r['S']==r['auc']==r['oscr']==1.
    collapsed=np.broadcast_to(z[:6][None,None,:,None],proxy.shape)
    for r in a.gallery(real,collapsed,.95).values():
        assert r['A']==1 and r['R']==0 and r['auc']==.5
    # An always-low score for every virtual radio favors only the real gallery.
    biased=proxy.copy()
    biased[:,:,:,-1]=z[125]
    test=a.gallery(real,biased,.95)
    assert test['real']['R']==1 and test['reverse']['A']==0 and test['mixed']['A']==.5


def test_gallery_validation_roles_and_perturbation_seed():
    from experiments.pamf_open_ground import gallery_audit as a
    from pathlib import Path
    import json
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_51.json').read_text())
    a.validate(cfg)
    assert list(a.ROWS)==cfg['rows']
    cfg52=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_52.json').read_text())
    assert cfg52==dict(cfg,run_id=cfg52['run_id'])
    a.validate(cfg52)
    with pytest.raises(ValueError):
        a.validate(dict(cfg,role='U_s'))
    with pytest.raises(ValueError):
        a.validate(dict(cfg,seeds=[a.outsiders.RADIO,a.DONOR,a.REGISTER]))
    assert not np.allclose(a.outsiders.profiles(90)[1],a.outsiders.profiles(90,a.PROFILE)[1])
    delta=a.displacement(torch.randn(15,6,90,2,256))
    assert delta.shape==(15,90,256) and torch.isfinite(delta).all()


def test_paired_negative_cost_and_e75_contract():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r, relative
    for index in ('50','53'):
        cfg=json.loads((Path(__file__).parents[1]/f'configs/pamf_transfer_{index}.json').read_text())
        r.validate(cfg)
        for row in cfg['rows']:
            assert r.duration(row)==25 and r.method(row)=='p60b' and row in r.EXPOSURE
    with pytest.raises(ValueError):
        r.validate(dict(cfg,relative={}))
    z=torch.randn(552,160,requires_grad=True)
    loss,stats=relative.objective(z,.94,relative.PLANS['swap18'])
    loss.backward()
    assert torch.isfinite(stats).all() and len(stats)==len(relative.COLUMNS)
    for part in [z.grad[:30],z.grad[30:48],z.grad[90:96],z.grad[96:522],z.grad[522:]]:
        assert part.abs().sum()>0
    assert z.grad[48:90].abs().sum()==0
    same=torch.tensor([.80,.81,.97])
    unknown=torch.tensor([.7,.8,.81])
    assert torch.allclose(relative.rank(same,unknown),relative.rank(same-.5,unknown-.5))
    assert relative.rank(same+.1,unknown)<relative.rank(same,unknown)


def test_swap_enrollment_bank_uses_matching_supports():
    from experiments.pamf_open_ground import relative, boundary
    from types import SimpleNamespace
    plan=boundary.plan(5550)
    ids=torch.arange(432).expand(5550,-1)
    bank=SimpleNamespace(plan=plan,count=432,ids=ids,info={})
    bank.delta=torch.zeros(15,432,256,dtype=torch.complex64)
    z=torch.randn(6,15,6,2,5,2,256)
    reg=relative.Registration(bank,z,[True]*5550)
    assert reg.batch(0).shape==(30,2,256)
    assert reg.draw[0].unique().numel()==30
    s,d,*_=plan[0]
    bank.delta[d,3,:]=1.j
    changed=reg.batch(0)
    bank.delta.zero_()
    delta=(changed-reg.batch(0)).abs().sum((1,2))>0
    assert delta.nonzero().flatten().tolist()==list(range(15,20))


def test_known_recovery_on_correct_rejected_only():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import reinforce as r
    for n,rows in r.ORDERED_ROWS.items():
        cfg=json.loads((Path(__file__).parents[1]/f'configs/pamf_transfer_{n}.json').read_text())
        assert cfg['rows']==rows
        r.validate(cfg)
        for row in rows:
            assert r.duration(row)==25 and r.method(row)=='p60b' and r.EXPOSURE[row]==cfg['exposure'][row]
        with pytest.raises(ValueError):
            r.validate(dict(cfg,exposure={}))
    x=torch.eye(160)
    z=torch.cat((x[:6].repeat_interleave(5,0),x[:6].repeat_interleave(3,0),x[:42],x[8:9].repeat(432,1)))
    z[30]=.8*x[0]+.6*x[6]
    z[31]=x[2]
    z.requires_grad_()
    v,_=r.outsiders.objective(z,.9,0.,.018)
    assert v.item()==pytest.approx(.004,abs=1.e-6)
    v.backward()
    assert z.grad[30].norm()>0 and z.grad[31:].abs().sum()==0


def test_known_threshold_is_l_only_and_constant_inside_epoch(monkeypatch):
    from types import SimpleNamespace
    from experiments.pamf_open_ground import reference_open as ro
    ep=ro.OpenEpisodes.__new__(ro.OpenEpisodes)
    ep.history=[]
    ep.empirical_plan=None
    ep.calibration=None
    reader=SimpleNamespace(training=False)
    assert ep.current_threshold(reader,0,.946)==.946 and not ep.history
    ep.mode='p60b'
    ep.calibration=object()
    def extract(net,source,mode):
        assert source is ep.calibration and net is reader and mode==ep.mode
        return None,torch.zeros(6300,160),None
    monkeypatch.setattr(ro,'extract',extract)
    monkeypatch.setattr(ro,'threshold',lambda z:.96 if z.shape==(15,6,70,160) else None)
    assert ep.current_threshold(reader,0,.946)==ep.current_threshold(reader,221,.946)==.946
    assert ep.current_threshold(reader,222,.946)==ep.current_threshold(reader,340,.946)==.96
    assert ep.history==[.946,.96]
    reader.training=True
    with pytest.raises(ValueError):
        ep.current_threshold(reader,444,.946)


def test_negative_control_and_optimized_repeats_match_first_seed():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r
    root=Path(__file__).parents[1]/'configs'
    cfg=json.loads((root/'pamf_transfer_56.json').read_text())
    r.validate(cfg)
    assert cfg['rows']==r.NEGATIVE_ROWS and len(cfg['rows'])==8
    for row in cfg['rows']:
        base,seed=r.NEGATIVE_REPEAT[row]
        assert seed in (2026092702,2026092703) and r.parent_name(row).endswith(str(seed))
        assert r.duration(row)==25 and r.method(row)==r.method(base)
        assert r.EXPOSURE[row]==r.EXPOSURE[base]
        assert r.RELATIVE.get(row)==r.RELATIVE.get(base)
        assert r.TRACKED.get(row)==r.TRACKED.get(base)
    with pytest.raises(ValueError):
        r.validate(dict(cfg,row_seeds=dict.fromkeys(cfg['rows'],r.SEED)))
    with pytest.raises(ValueError):
        r.validate(dict(cfg,track=dict.fromkeys(cfg['rows'],1)))


def test_dual_pool_registration_and_distinct_negative_counts():
    from experiments.pamf_open_ground import analytic_pool as a, synthetic
    schedule,info=a.schedule()
    assert schedule.shape==(5550,15,66)
    assert info['unknown']==2497500 and info['profiles']==2160
    assert info['known_per_profile_min']>0 and info['distinct_unknown']>63000
    assert not set(range(a.START,a.START+a.POOLS)).intersection([synthetic.TRAIN,synthetic.HELD,2026122942,*synthetic.FRESH,*range(2026123101,2026123125)])
    for i in (0,221,222,5549):
        p=schedule[i]
        assert np.all(p//2376==(p//2376)[:,0:1]) and len(np.unique(p[:,0]//2376))==15
        assert np.all((p[:,:30]%11)<5) and np.all((p[:,30:]%11)>=5)
        assert np.all(p[:,0]//396%6!=p[:,30]//396%6)
        tx=p//11%36
        assert np.array_equal(tx[:,:30],np.repeat(tx[:,30:36],5,axis=1))
        assert np.array_equal(np.sort(tx[:,30:],axis=1),np.broadcast_to(np.arange(36),(15,36)))
        assert np.array_equal((tx[:,30:36]+18)%36,tx[:,36:42])


def test_analytic_identity_supervision_and_gradient():
    from experiments.pamf_open_ground import analytic_pool as a
    z=torch.eye(160)
    supports=z[:6].repeat_interleave(5,0)
    correct=torch.cat([supports,z[:36]]).repeat(15,1)
    swapped=torch.cat([supports,z[6:12],z[:6],z[12:36]]).repeat(15,1)
    assert a.objective(correct,.8,a.PLANS['wave54'])[0]<a.objective(swapped,.8,a.PLANS['wave54'])[0]
    x=torch.randn(990,160,requires_grad=True)
    v,h=a.objective(x,.94,a.PLANS['class54'])
    assert h.shape==(9,) and torch.isfinite(h).all()
    v.backward()
    assert torch.all(x.grad.abs().sum(1)>0)


def test_order_preserves_donor_and_delays_only_new_offset():
    from experiments.pamf_open_ground import channel_order as c
    ix=np.arange(27000).reshape(15,6,300)[:,:,20:110]
    who,full,base,delta=c.make_base(torch.randn(15,6,90,2,256),ix)
    assert np.array_equal(np.sort(who),ix.ravel())
    assert np.array_equal(who.reshape(15,540)//1800,np.broadcast_to(np.arange(15)[:,None],(15,540)))
    torch.testing.assert_close(full-base,delta.expand_as(base))
    impulse=torch.zeros_like(delta)
    impulse[...,3]=1.
    arms=c.versions(base,base,impulse)
    assert tuple(arms)==c.ARMS
    torch.testing.assert_close(arms['before'],arms['zero'])
    shifted=torch.zeros_like(delta)
    shifted[...,27]=1.
    torch.testing.assert_close(arms['lag24'],c.virtual.normalize(arms['zero']+shifted))
    assert not torch.allclose(arms['lag24'],arms['after'])


def test_order_audit_fixed_v_and_seeds():
    from experiments.pamf_open_ground import channel_order as c
    from pathlib import Path
    import json
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_58.json').read_text())
    c.validate(cfg)
    with pytest.raises(ValueError):
        c.validate(dict(cfg,role='L_s'))
    with pytest.raises(ValueError):
        c.validate(dict(cfg,epochs=1))
    cfg['parents'][c.ROWS[0]]['mix0']=cfg['parents'][c.ROWS[1]]['mix0']
    with pytest.raises(ValueError):
        c.validate(cfg)
    from tools.pamf_registration_toggle import toggle
    original=np.eye(6)
    other=np.array([.1,.2,.81,.7,.91,.8])
    score=np.array([.9,.1,.82,.75,.9,.9])
    r=toggle(score,other,original,.8)
    assert r['switch']==pytest.approx(100/6) and r['high']==pytest.approx(200/6)


def test_membership_validates_matched_order_and_original_model():
    from experiments.pamf_open_ground import reinforce as r
    from pathlib import Path
    import json
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_59.json').read_text())
    r.validate(cfg)
    for field,value in [('member_channel',2026122901),('member',{}),('epoch_offset',0)]:
        with pytest.raises(ValueError):
            r.validate(dict(cfg,**{field:value}))


def test_member_decision_rejects_absent_and_accepts_returning_radio():
    from experiments.pamf_open_ground import membership as m
    h=torch.eye(160)
    z=torch.zeros(882,160)
    z[:30]=h[:6].repeat_interleave(5,dim=0)
    z[30:48]=h[:6].repeat_interleave(3,dim=0)
    z[90:162]=h[6:78]
    z[522:]=h[6:78].repeat_interleave(5,dim=0)
    for mixed in (False,True):
        good,stats=m.objective(z,.95,m.PLANS['pre54'],mixed)
        bad,rev=m.objective(z,.95,m.PLANS['flipPre'],mixed)
        assert good < bad and stats[5]==1 and rev[5]<.5
    z=(z+.04*torch.randn_like(z)).requires_grad_()
    loss,log=m.objective(z,.98,m.PLANS['bound54'],True)
    loss.backward()
    assert log.shape==(len(m.COLUMNS),) and torch.isfinite(z.grad).all()
    assert all(z.grad[a:b].abs().sum()>0 for a,b in [(0,30),(30,48),(90,162),(522,882)])
    assert z.grad[162:522].abs().sum()==0
    assert m.objective(z[:522],.95,m.PLANS['pre0'],True)[0]==0


def test_member_pool_precedes_channel_and_preserves_donor_pair(monkeypatch):
    from experiments.pamf_open_ground import membership as m
    from types import SimpleNamespace
    monkeypatch.setattr(m,'N',72)
    rng=np.random.default_rng(151)
    clean=rng.normal(size=(6300,2,256)).astype(np.float32)
    index=np.arange(6300).reshape(15,6,70)
    source=(clean,index,np.arange(6300)//1260,np.arange(6300)//420%3,np.arange(6300))
    original=SimpleNamespace(delta=.1*torch.randn(15,72,256,dtype=torch.complex64),
        plan=[(i%6,0,4,0,0,None) for i in range(5550)],
        ids=torch.arange(72).repeat(5550,6),info={})
    mask=np.arange(5550)%5<2
    logs=[]
    def mock(iq,indices,rx,day,keys,scene,training_seed):
        assert training_seed==m.CHANNEL and len(keys)==len(set(keys))==len(iq)==len(indices)
        assert np.all(rx==np.arange(1080)//216)
        assert np.all(day==np.arange(1080)//72%3)
        logs.append((keys,scene,iq[0]))
        return np.roll(iq,24,axis=-1)
    monkeypatch.setattr(m,'simulate',mock)
    pairs=m.make_draws()
    assert np.all(np.diff(np.sort(pairs),axis=-1)>0)
    old=m.Bank(source,original,mask,m.PLANS['post0'])
    new=m.Bank(source,original,mask,m.PLANS['pre54'])
    assert old.batch(1).shape==(432,2,256) and new.batch(1).shape==(792,2,256)
    assert new.info['registered_virtual_queries']==399600 and new.info['mixed_steps']==2220
    for i in range(6):
        assert logs[i][:2]==logs[i+6][:2] and not np.allclose(logs[i][2],logs[i+6][2])
    assert not torch.allclose(old.batch(0),new.batch(0)[:432])
    assert torch.allclose(new.batch(0)[432:437],new.support[0,0])
    with pytest.raises(ValueError):
        m.Bank((np.zeros(27000),*source[1:]),original,mask,m.PLANS['pre54'])


def test_prechannel_member_repeats_use_matched_e50_and_first_seed_conditions():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r
    root=Path(__file__).parents[1]/'configs'
    cfg=json.loads((root/'pamf_transfer_60.json').read_text())
    r.validate(cfg)
    assert cfg['rows']==r.MEMBER_ROWS and len(cfg['rows'])==8
    for row in cfg['rows']:
        base,seed=r.MEMBER_REPEAT[row]
        assert seed in (2026092702,2026092703) and r.parent_name(row).endswith(str(seed))
        assert r.duration(row)==25 and r.method(row)==r.method(base)
        assert r.MEMBER[row]==r.MEMBER[base]==cfg['member'][row]
        assert r.EXPOSURE[row]==r.EXPOSURE[base]
        assert r.RELATIVE.get(row)==r.RELATIVE.get(base)
        assert r.TRACKED.get(row)==r.TRACKED.get(base)
    with pytest.raises(ValueError):
        r.validate(dict(cfg,row_seeds=dict.fromkeys(cfg['rows'],r.SEED)))
    with pytest.raises(ValueError):
        r.validate(dict(cfg,member=dict.fromkeys(cfg['rows'],[1,0,0,0])))


def test_measured_guard_uses_only_same_scene_and_protects_right_query():
    from experiments.pamf_open_ground import membership as m
    base=torch.eye(160)
    z=torch.cat([base[:6].repeat_interleave(5,dim=0),base[:6].repeat_interleave(3,dim=0)])
    z[30]=.9*base[0]+.43589*base[8]
    z[31]=.98*base[1]+.199*base[0]
    z=z.requires_grad_()
    skip,log=m.scene_guard(z,.95,[.054,.054],True)
    assert skip==0 and torch.count_nonzero(log)==0
    cost,log=m.scene_guard(z,.95,[.054,0],False)
    assert cost>0 and log[0]>0 and log[1]>0 and log[2]==pytest.approx(16/18)
    cost.backward()
    assert z.grad[30].norm()>0 and z.grad[31].norm()==0
    z.grad=None
    joint,log=m.scene_guard(z,.95,[.054,.054],False)
    assert joint>cost
    joint.backward()
    assert z.grad[31].norm()>0 and torch.isfinite(z.grad).all()


def test_measured_guard_preserves_parent_conditions():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r
    root=Path(__file__).parents[1]/'configs'
    cfg=json.loads((root/'pamf_transfer_61.json').read_text())
    r.validate(cfg)
    for row in cfg['rows']:
        base='pre162_e75' if row.startswith('p') else 'bound54_e75'
        assert r.MEMBER[row]==r.MEMBER[base] and r.ROW_SEEDS[row]==r.SEED
        assert r.TRACKED[row]==r.TRACKED[base]
    with pytest.raises(ValueError):
        r.validate(dict(cfg,scene_guard={}))


def test_fresh_gallery_disjoint_hardware_and_fixed_roles():
    from experiments.pamf_open_ground import fresh_gallery as a, analytic_pool
    import json
    from pathlib import Path
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_62.json').read_text())
    a.validate(cfg)
    with pytest.raises(ValueError):
        a.validate(dict(cfg,role='U_s'))
    with pytest.raises(ValueError):
        a.validate(dict(cfg,positions=[20,110]))
    with pytest.raises(ValueError):
        a.validate(dict(cfg,populations=a.synthetic.FRESH))
    assert not set(a.POPULATIONS).intersection(set(a.new_population.POPULATIONS+a.synthetic.FRESH) |
                                              set(range(analytic_pool.START,analytic_pool.START+60)))
    k0,x0=a.outsiders.profiles(90,a.HARDWARE)
    k1,x1=a.alternate()
    assert np.array_equal(k0,k1) and not np.allclose(x0,x1)
    np.testing.assert_allclose(np.linalg.norm(x1,axis=1),np.ones(90))
    t=torch.randn(15,6,90,2,256)
    d=a.ga.displacement(t,response=(k0,x0))
    alt=a.ga.displacement(t,response=(k1,x1))
    assert not torch.allclose(d,alt)
    torch.testing.assert_close(d.norm(dim=-1),alt.norm(dim=-1))
    assert not torch.allclose(d,a.ga.displacement(t))


def test_qualified_measured_protection_repeats_match_first_seed():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r
    root=Path(__file__).parents[1]/'configs'
    cfg=json.loads((root/'pamf_transfer_63.json').read_text())
    r.validate(cfg)
    assert cfg['rows']==r.GUARD_ROWS and len(cfg['rows'])==12
    for row in cfg['rows']:
        base,seed=r.GUARD_REPEAT[row]
        assert seed in (2026092702,2026092703) and r.parent_name(row).endswith(str(seed))
        assert r.duration(row)==25 and r.method(row)==r.method(base)
        assert r.SCENE_GUARD[row]==r.SCENE_GUARD[base]==cfg['scene_guard'][row]
        assert r.MEMBER[row]==r.MEMBER[base]==cfg['member'][row]
        assert r.EXPOSURE[row]==r.EXPOSURE[base]
        assert r.RELATIVE.get(row)==r.RELATIVE.get(base)
        assert r.TRACKED.get(row)==r.TRACKED.get(base)
    with pytest.raises(ValueError):
        r.validate(dict(cfg,row_seeds=dict.fromkeys(cfg['rows'],r.SEED)))
    with pytest.raises(ValueError):
        r.validate(dict(cfg,scene_guard=dict.fromkeys(cfg['rows'],[.054,.054])))


def test_analytic_reciprocal_views_preserve_cells_and_change_only_sibling_roles():
    from experiments.pamf_open_ground import reciprocal as a
    data,_=a.pool.schedule()
    normal=a.reciprocal(data[:12],False)
    flipped=a.reciprocal(data[:12],True)
    assert normal.shape==(12,10,96)
    assert np.array_equal(normal[:,:,:60],flipped[:,:,:60])
    assert np.array_equal(normal[:,:,60:66],flipped[:,:,66:72])
    assert np.array_equal(normal[:,:,66:72],flipped[:,:,60:66])
    assert np.array_equal(normal[:,:,72:],flipped[:,:,72:])
    assert np.array_equal(normal[:,:,:60:5]//11%36,normal[:,:,60:72]//11%36)
    assert np.all((normal[:,:,:60]%11)<5) and np.all((normal[:,:,60:]%11)>=5)
    ids=normal[:,:,60:]//11%36
    assert np.all(np.sort(ids,axis=-1)==np.arange(36))
    data[0,0,36]=data[0,0,30]
    with pytest.raises(ValueError):
        a.reciprocal(data[:1],False)


def test_reciprocal_same_query_orders_and_backpropagates():
    from experiments.pamf_open_ground import reciprocal as a
    rows=torch.eye(160)[:36]
    clean=rows[:12].repeat_interleave(5,dim=0)
    q=torch.cat([clean,rows]).repeat(10,1)
    swap=torch.cat([clean,rows[6:12],rows[:6],rows[12:]]).repeat(10,1)
    for mode in ('raw54','rel54','gateRel54'):
        loss,log=a.objective(q,.95,a.PLANS[mode])
        bad,flip=a.objective(swap,.95,a.PLANS[mode])
        assert loss<bad and log[6]==1 and flip[6]==0 and log[8]==1
        x=(q+.08*torch.randn_like(q)).requires_grad_()
        a.objective(x,.95,a.PLANS[mode])[0].backward()
        assert torch.isfinite(x.grad).all()
        grad=x.grad.reshape(10,96,160)
        assert all(grad[:,i:j].norm()>0 for i,j in [(0,30),(30,60),(60,66),(66,72),(72,96)])


def test_pair_arms_match_bound18_and_separate_evaluation():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_64.json').read_text())
    r.validate(cfg)
    for row in cfg['rows']:
        for tab in (r.TRACKED,r.RELATIVE,r.MEMBER,r.EXPOSURE):
            assert tab[row]==tab['bound18_e75']
    with pytest.raises(ValueError):
        r.validate(dict(cfg,pair_seed=cfg['fresh'][0]))
    with pytest.raises(ValueError):
        r.validate(dict(cfg,pair_tasks=6))


def test_memory_bounded_open_preserves_paired_loss_gradient_and_eval_state():
    from experiments.pamf_open_ground import reference_open as r, reciprocal as pair
    from types import SimpleNamespace
    class Reader(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base=torch.nn.Sequential(torch.nn.Linear(17,160),torch.nn.BatchNorm1d(160),
                                          torch.nn.Dropout(.25))
            self.response_projection=torch.nn.Linear(17,160)
            self.core=SimpleNamespace(id_backbone=SimpleNamespace(cls_head=torch.nn.Linear(160,6)))
        def features(self,x):
            return self.base(x)+.02*self.response_projection(x)
    torch.manual_seed(8)
    net=Reader().eval()
    x=torch.randn(960,17)
    before=net.base[1].running_mean.clone()
    expected=r.capture(net,x,.01)[1]
    loss,_=pair.objective(expected,.97,pair.PLANS['gateRel54'])
    loss.backward()
    gradients=[p.grad.clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True)
    actual=r.memory_bounded_open(net,x,.01)
    net.train()
    trial,_=pair.objective(actual,.97,pair.PLANS['gateRel54'])
    trial.backward()
    assert net.training and net.base.training and not net.response_projection._forward_hooks
    torch.testing.assert_close(net.base[1].running_mean,before)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(loss,trial)
    for p,g in zip(net.parameters(),gradients):
        torch.testing.assert_close(p.grad,g,rtol=2e-4,atol=1e-6)
    assert r.memory_bounded_open(net.eval(),x[:882],.01).shape==(882,160)


def test_protected_fresh_panel_matches_exact_paired_models_without_development_reprediction():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import fresh_protected as fresh
    root=Path(__file__).parents[1]/'configs'
    cfg=json.loads((root/'pamf_transfer_66.json').read_text())
    fresh.validate(cfg)
    prior=json.loads((root/'pamf_transfer_62.json').read_text())
    fresh.panel.validate(prior)
    for key in ('seeds','hardware','panels','populations','positions','source_run'):
        assert cfg[key]==prior[key]
    for row,sd in cfg['seeds'].items():
        parent=61 if sd==2026092701 else 63
        training=json.loads((root/f'pamf_transfer_{parent}.json').read_text())
        for m in cfg['methods']:
            run,arm=cfg['parents'][row][m].split('/')
            assert run==training['run_id'] and training['row_seeds'][arm]==sd
    with pytest.raises(ValueError):
        fresh.validate(dict(cfg,methods=prior['methods']))


def test_packaged_packet_has_no_training_data_and_preserves_gradients(tmp_path):
    from experiments.pamf_open_ground import frozen_packet as p
    from types import SimpleNamespace
    class Reader(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net=torch.nn.Linear(512,160)
            self.response_projection=torch.nn.Linear(512,160)
            self.cls=torch.nn.Linear(160,6,bias=False)
            self.core=SimpleNamespace(id_backbone=SimpleNamespace(cls_head=self.cls))
        def features(self,x):
            u=x.flatten(1)
            return self.net(u)+.1*self.response_projection(u)
        def classify_features(self,z):return self.cls(z)
    x=torch.randn(91,2,256)
    src=Reader().eval().requires_grad_(False)
    for mixed in (False,True):
        m=p.Packet(src,mixed).eval().requires_grad_(False)
        f=tmp_path/('trace'+str(mixed)+'.pt')
        torch.jit.save(torch.jit.trace(m,x[:1],check_trace=False),str(f))
        test=torch.jit.load(str(f)).eval()
        result=p.verify(m,test,x[1:])
        assert max(result['max_errors'])<2e-4 and result['gradient_relative_error']<1e-3
        z,opened,logits=test(x[:4])
        torch.testing.assert_close(logits,src.classify_features(src.features(x[:4])))
        torch.testing.assert_close(opened.norm(dim=1),torch.ones(4))


def test_packet_frozen_ancestors_and_source_scope():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import frozen_packet as a
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_67.json').read_text())
    a.validate(cfg)
    with pytest.raises(ValueError):
        a.validate(dict(cfg,role='V'))
    cfg['parents'][a.ROWS[0]]['pOwn54']=cfg['parents'][a.ROWS[1]]['pOwn54']
    with pytest.raises(ValueError):
        a.validate(cfg)


def test_single_packet_trace_keeps_four_windows_per_example():
    import sys
    from experiments.pamf_open_ground.frozen_packet import trace_batch

    class Sinc(torch.nn.Conv1d):
        def forward_iq_pair(self,x):
            b=int(x.size(0))
            return self(x.reshape(b*2,1,64)).reshape(b,4,64)

    class Timed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.sinc=Sinc(1,2,1,bias=False)
        def forward(self,x):
            p=self.sinc.forward_iq_pair(x)
            t=torch.linspace(0,1,64,device=x.device)[None,:].expand(len(p)*4,-1)
            return torch.cat((p.flatten(0,1),t),dim=1)
    net=Timed().eval().requires_grad_(False)
    samples=torch.randn(84,2,64)
    module=sys.modules[__name__]
    original=getattr(module,'len',None)
    graph=trace_batch(net,samples[:1],module,net.sinc)
    assert getattr(module,'len',None)==original
    for count in (1,5,84):
        torch.testing.assert_close(graph(samples[:count]),net(samples[:count]))


def test_isolated_front_is_fixed_and_never_changes_controls():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import frozen_front as r
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_70.json').read_text())
    r.validate(cfg)
    for changes in ({'selection_allowed':True},{'role':'target'},{'diagnostic_only':False},
                    {'window':'phase2_aligned'},{'front':'alternative'},{'claim':'clean'}):
        with pytest.raises(ValueError):r.validate(dict(cfg,**changes))


def test_recovery_uses_same_operation_only_on_practical_probes(monkeypatch):
    from experiments.pamf_open_ground import frozen_front as r
    x=np.arange(6*36*11*2*256,dtype=np.float32).reshape(6,36,11,2,256)
    monkeypatch.setattr(r.synthetic,'synthesize',lambda *args:x.copy())
    monkeypatch.setattr(r,'recover',lambda front,iq:iq+5.)
    recovered=r.recover_analytic(None,123).reshape(x.shape)
    assert np.array_equal(recovered[:,:,:5],x[:,:,:5])
    assert np.array_equal(recovered[:,:,5:],x[:,:,5:]+5.)


def test_measured_device_draws_and_receiver_equivariance():
    from experiments.pamf_open_ground import empirical as e
    w, active = e.coefficients(1728, .5)
    np.testing.assert_allclose(w.sum(1), 0., atol=2e-14)
    np.testing.assert_allclose((w*w).sum(1), 5/6, atol=2e-14)
    np.testing.assert_allclose(w[np.arange(1728),np.arange(1728)%6], .625)
    assert active.reshape(-1,6).sum(0).tolist()==[144]*6
    rng=torch.Generator().manual_seed(1234)
    cells=torch.randn((15,6,256),generator=rng,dtype=torch.complex64)
    original=torch.randn((15,1728,256),generator=rng,dtype=torch.complex64)
    base,info=e.profiles(cells,original,0)
    center=cells.mean(1,keepdim=True)
    expected=center+.75*(cells[:,torch.arange(1728)%6]-center)+original
    torch.testing.assert_close(base,expected,atol=0,rtol=0)
    assert info['empirical_profiles']==0
    hybrid,d=e.profiles(cells,original,.5)
    full,_=e.profiles(cells,original,1)
    mask=torch.tensor(active.tolist())
    torch.testing.assert_close(hybrid[:,mask],full[:,mask])
    torch.testing.assert_close(hybrid[:,~mask],base[:,~mask])
    assert d['empirical_profiles']==864 and d['nearest_min']>0.
    shifted,_=e.profiles(cells+(.8-1.2j),original,1)
    torch.testing.assert_close(shifted,full+(.8-1.2j))
    with pytest.raises(ValueError):
        e.profiles(cells[1:],original,.5)


def test_native_guard_preserves_member_and_rejects_sibling():
    from experiments.pamf_open_ground import empirical as e
    own=torch.tensor([.92,.80,.99],requires_grad=True)
    bad=torch.tensor([.86,.98,.5],requires_grad=True)
    loss,stats=e.protect(own,bad,.95)
    loss.backward()
    assert own.grad[0]<0 and own.grad[1]==0 and bad.grad[1]>0
    assert stats[2].item()==pytest.approx(1/3) and stats[3].item()==pytest.approx(1/3)
    # Each of the 72 enrolled probes sees its own support and a paired replacement.
    x=torch.eye(160)
    z=torch.zeros(882,160)
    z[:30]=x[:6].repeat_interleave(5,dim=0)
    z[30:48]=x[:6].repeat_interleave(3,dim=0)
    z[90:162]=x[:72]
    z[522:]=x[:72].repeat_interleave(5,dim=0)
    z[90]=.9*x[0]+.43589*x[90]
    z.requires_grad_()
    real,_=e.objective(z,.95,e.PLANS['hybKeep'])
    joint,stat=e.objective(z,.95,e.PLANS['hybPair'])
    assert real==0 and joint>0 and stat.numel()==len(e.COLUMNS)
    joint.backward()
    assert z.grad[90].norm()>0 and z.grad[162:522].norm()==0
    with pytest.raises(ValueError):
        e.objective(z[:-1],.95,e.PLANS['hybKeep'])


def test_empirical_matrix_only_reuses_matched_e50():
    from experiments.pamf_open_ground import reinforce as r
    from pathlib import Path
    import json
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_71.json').read_text())
    r.validate(cfg)
    assert len(cfg['rows'])==8
    for row in cfg['rows']:
        assert r.MEMBER[row]==r.MEMBER['pOwn54_e75'] and r.duration(row)==25
        assert r.parent_name(row)==r.parent_name('pOwn54_e75')
    for k,v in [('empirical',{}),('empirical_seed',0),('scene_guard',{}),('member',{}),
                ('steps',666),('row_seeds',{}),('target_counts',[168000])]:
        with pytest.raises(ValueError):
            r.validate(dict(cfg,**{k:v}))


def test_leave_radio_out_signal_construction_only_observes_five():
    from experiments.pamf_open_ground import radio_realism as a
    rng=np.random.default_rng(4811)
    def rand(shape):
        return rng.normal(size=shape)+1j*rng.normal(size=shape)
    all_iq=rand((1,1,1,256))+.02*rand((1,6,1,256))+.03*rand((15,6,300,256))
    all_iq/=a.rms(all_iq)
    with pytest.raises(ValueError):
        a.construct(all_iq,a.DRAW)
    v=all_iq[:,:5]
    result=a.construct(v,a.DRAW)
    assert set(result)==set(a.ARMS)-{'real'} and len(a.PAIRS)==120
    for name,z in result.items():
        assert z.shape==(15,30,6,256)
        np.testing.assert_allclose(a.rms(z),1.,atol=2e-6)
        d=a.describe(v[:,:,:5],z)
        assert d.shape==(30,9) and np.isfinite(d).all()
    # A measurement outside the five permitted devices has no influence.
    all_iq[:,5]=500.
    other=a.construct(all_iq[:,:5],a.DRAW)
    for k,z in result.items():
        np.testing.assert_array_equal(z,other[k])
    empirical=v[:,:,5:75].mean(2)
    _,dx=a.directions(empirical,a.DRAW,30)
    np.testing.assert_allclose(a.rms(dx['emp']),a.rms(dx['escape60']),atol=1e-8)
    tx=empirical-empirical.mean(1,keepdims=True)
    dot=(dx['escape100']@tx.conj().transpose(0,2,1)).real
    assert np.max(abs(dot))<1e-7
    assert not np.array_equal(result['copy'],result['gain'])


def test_realism_audit_requires_balanced_unevaluated_folds():
    from experiments.pamf_open_ground import radio_realism as a
    from pathlib import Path
    import json
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_72.json').read_text())
    a.validate(cfg)
    for k,v in [('role','U_s'),('held',[2]),('steps',1),('arms',['emp']),('scenes',['clean'])]:
        with pytest.raises(ValueError):
            a.validate(dict(cfg,**{k:v}))
    fields=np.random.default_rng(1234).random((6,30,9))
    assert a.compare(fields,fields[::-1])[1]==0.
    assert a.compare(fields,fields+.12)[1]>0
    with pytest.raises(ValueError):
        a.compare(fields,np.ones((4,30,9)))


def test_candidate_offsets_are_independent_of_common_receiver_and_size_corrected():
    from experiments.pamf_open_ground import radio_variation as v
    rng=np.random.default_rng(729)
    tx=rng.normal(size=(15,5,256))+1j*rng.normal(size=(15,5,256))
    common=rng.normal(size=(15,1,256))+1j*rng.normal(size=(15,1,256))
    base=v.audit.coeff(5,30,487,True)@(tx-tx.mean(1,keepdims=True))
    for method in v.VARIANTS:
        value=v.direction(tx,487,30,method)
        assert np.isfinite(value).all()
        np.testing.assert_allclose(v.direction(tx+common,487,30,method),value,atol=1e-11)
        if 'independent' not in method:
            scale=1. if method=='phase' else np.sqrt(1.5)
            np.testing.assert_allclose(v.audit.rms(value),scale*v.audit.rms(base))
    assert v.direction(np.zeros((15,6,256),complex),487,1728,'phase').shape==(15,1728,256)


def test_six_fold_controls_require_the_right_prediction_root():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import radio_variation as v
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_73.json').read_text())
    v.validate(c)
    for a in (dict(role='U_s'),dict(model_seed=123),dict(reuse='other'),dict(held=[1,5]),
              dict(arms=['real']),dict(draw=0),dict(steps=5)):
        with pytest.raises(ValueError):
            v.validate(dict(c,**a))


def test_two_held_radio_positions_and_donors_are_disjoint():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import radio_neighbors as m
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_74.json').read_text())
    m.validate(c)
    for bad in (dict(role='U_s'),dict(positions=[0,45]),dict(held=[[0,2]]),dict(arms=m.ARMS[:-1])):
        with pytest.raises(ValueError):
            m.validate(dict(c,**bad))
    rng=np.random.default_rng(8297)
    v=np.ones((15,6,45,256),complex)+.1*rng.normal(size=(15,6,45,256))
    v=v+.02j*rng.normal(size=v.shape)
    v=v/m.audit.rms(v)
    with pytest.raises(ValueError):
        m.make(v,m.START)
    banks=m.make(v[:,:4],m.START)
    assert set(banks)==set(m.ARMS)-{'real'}
    for arm,z in banks.items():
        assert z.shape==(15,8,6,256)
        assert m.audit.describe(v[:,:4,:5],z).shape==(8,9)
        assert m.pair_fields(z).shape==(4,4)
        np.testing.assert_allclose(m.audit.rms(z),1.,atol=2.e-6)
    held=m.two_real(v[:,4:])
    np.testing.assert_array_equal(held[:,::2,5],v[:,4,5:24:6])
    np.testing.assert_array_equal(held[:,1::2,5],v[:,5,5:24:6])
    np.testing.assert_array_equal(banks['copy'][:,4:,5],v[:,:4,-1])
    for q in range(8):
        assert (q^1)%2!=q%2 and (q^1)//2==q//2
    gaps=m.pair_fields(held)
    assert m.difference(gaps,gaps[::-1],m.PAIR_FIELDS)[1]==0.
    assert m.difference(gaps*1.02,gaps,m.PAIR_FIELDS)[1]>0


def test_signal_proximity_replaces_only_the_counterpart_and_is_reciprocal():
    from experiments.pamf_open_ground import measured_pairs as m
    x=np.arange(72)
    ids=np.stack([x,x[::-1]]).copy()
    y=np.r_[np.arange(36),np.arange(36)+.01]
    dd=abs(y[None,:]-y[:,None])
    index,before,after=m.pairing(ids,dd)
    assert after<.02 and before>5 and index.shape==(2,12,6)
    for k in range(2):
        assert np.array_equal(np.take_along_axis(index[k],index[k],axis=0),
                              np.broadcast_to(np.arange(12)[:,None],(12,6)))
        assert (index[k]!=np.arange(12)[:,None]).all()
    ids[0,0]=ids[0,6]
    with pytest.raises(ValueError):
        m.pairing(ids,dd)


def test_alternative_query_loss_and_model_seed_are_matched():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import membership, empirical, reinforce as r
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_75.json').read_text())
    r.validate(cfg)
    for row in cfg['rows']:
        assert r.duration(row)==25 and r.parent_name(row)==r.parent_name('pOwn54_e75')
        assert r.MEMBER[row]==r.MEMBER['pOwn54_e75']
    for arg in (dict(measured_pairs={}),dict(measured_seed=0),dict(member={}),dict(steps=5560),dict(scene_guard={})):
        with pytest.raises(ValueError):
            r.validate(dict(cfg,**arg))
    z=torch.randn(882,160,requires_grad=True)
    index=(torch.arange(12)^1)[:,None].expand(12,6)
    for mix in (False,True):
        args=(z,.97,[1,.162,0,0],mix)
        torch.testing.assert_close(membership.objective(*args)[0],membership.objective(*args,index)[0])
    plan=empirical.PLANS['hybPair']
    torch.testing.assert_close(empirical.objective(z,.97,plan)[0],empirical.objective(z,.97,plan,index)[0])
    partner=(torch.arange(12)^2)[:,None].expand(12,6)
    a,_=membership.objective(z,.97,[1,.162,0,0],False,partner)
    b,_=empirical.objective(z,.97,plan,partner)
    (a+b).backward()
    assert z.grad[90:162].norm()>0 and z.grad[522:].norm()>0 and z.grad[162:522].norm()==0


def test_changing_roster_uses_disjoint_domains_and_balanced_roles(monkeypatch):
    from experiments.pamf_open_ground import changing_roster as c
    import json
    from pathlib import Path
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_76.json').read_text())
    c.validate(cfg)
    for patch in (dict(role='U_s'),dict(parents={}),dict(steps=1),dict(shots=5),dict(stages=[6,26])):
        with pytest.raises(ValueError):
            c.validate(dict(cfg,**patch))
    draws,order,scene=c.draw()
    assert sorted(order.ravel())==list(range(90))
    assert all(len(set(f.ravel()))==990 and f.max()<1182 for f in draws)
    assert (scene[:,:,:,5:]==np.arange(6)).all()
    for d,r in enumerate(c.sources()):
        assert len(set(r//3))==4 and all(r//3!=(d//2)//3) and all(r%3!=(d//2)%3)
    # The same 6 real + 30 proxy identities are queried at every enrollment prefix.
    rng=np.random.default_rng(861)
    x=rng.normal(size=(15,6,300,256))+1j*rng.normal(size=(15,6,300,256))
    x/=c.radios.rms(x)
    for style in c.STYLES:
        z=c.construct(x,style,draws,order)
        assert z.shape==(15,3,36,11,256)
        np.testing.assert_array_equal(z[:,:,:6],x[:,:,70:103].reshape(15,6,3,11,256).transpose(0,2,1,3,4))
        np.testing.assert_allclose(c.radios.rms(z),1.)
    def sim(iq,take,rx,day,keys,sc):
        assert len(set(keys))==len(keys)==len(iq)==17820
        return iq[take]
    monkeypatch.setattr(c,'simulate',sim)
    matched=c.channels(z,np.arange(27000).reshape(15,6,300),np.zeros(27000),np.zeros(27000),
                       ['sample'+str(j) for j in range(27000)],scene)
    np.testing.assert_array_equal(matched,c.radios.packet(z))


def test_changing_roster_joint_success_before_and_after_same_probe():
    from experiments.pamf_open_ground import changing_roster as c
    h=np.eye(36,160,dtype=np.float32)
    data=np.concatenate([np.broadcast_to(h[None,None,:,None],(15,3,36,k,160)).reshape(-1,160)
                         for k in (5,11)])
    for tag in c.TAGS:
        z=c.similarity(data,tag)
        results=c.metrics(z,.5)
        assert len(results)==5 and all(r['A']==r['R']==r['H']==r['auc']==r['oscr']==1 for r in results)
        assert all(r['joint']==1 for r in results[1:])
        assert sum(r['added'] for r in results[1:])==20*6*30*3
        z[:,:,6,:,1]=.9
        changed=c.metrics(z,.5)
        assert changed[1]['pre_R']==changed[1]['joint']==.5
        assert changed[1]['A']==changed[1]['post_A']==1
        z[:,:,6,:,6]=.85
        z[:,:,6,:,1]=.05
        changed=c.metrics(z,.92)
        assert changed[1]['post_loss']==.5 and changed[1]['post_A']==changed[1]['joint']==.5


def test_open_registration_export_freezes_selected_student_and_seed():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import paired_export as e
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_78.json').read_text())
    e.validate(c)
    for patch in (dict(role='V'),dict(role='U_s'),dict(parents={}),dict(steps=1),
                  dict(methods=['E50','pOwn54']),dict(model_seed=2026092702)):
        with pytest.raises(ValueError):
            e.validate(dict(c,**patch))


def test_native_rejection_loss_and_hard_quartile_use_only_their_roles():
    from experiments.pamf_open_ground import native_rejection as a
    x=torch.randn(882,160,generator=torch.Generator().manual_seed(777))
    x[:30]=torch.eye(160)[:6].repeat_interleave(5,dim=0)
    x[30]=x[0]+.2*x[30]
    x[90]=x[522:527].mean(0)+.01*x[90]
    for arm,size in [('pool54',432),('upper54',108),('rank54',432),('joint54',432)]:
        z=x.clone().requires_grad_()
        loss,stats=a.objective(z,.2,a.PLANS[arm])
        assert len(stats)==len(a.COLUMNS) and stats[1]>=stats[0] and stats[-1]==loss
        loss.backward()
        assert (z.grad[90:522].norm(dim=1)>0).sum()==size
        assert z.grad[48:90].abs().sum()==0 and torch.isfinite(z.grad).all()
        if arm=='joint54':
            assert z.grad[522:].norm()>0 and z.grad[30:48].norm()>0
        else:
            assert z.grad[522:].norm()==0
    with pytest.raises(ValueError):
        a.objective(z[:-1],.95,a.PLANS['pool18'])


def test_native_rejection_matches_frozen_full_radio_schedule():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_77.json').read_text())
    r.validate(c)
    for name in c['rows']:
        assert r.ROW_SEEDS[name]==2026092701 and r.duration(name)==25
        for table in (r.MEMBER,r.EMPIRICAL,r.PAIRED_RADIOS,r.SCENE_GUARD,r.EXPOSURE):
            assert table[name]==table['fullRandG_e75']
    for override in (dict(native_rejection={}),dict(measured_seed=12),dict(steps=10),
                     dict(row_seeds={}),dict(empirical={}),dict(guard={})):
        with pytest.raises(ValueError):
            r.validate(dict(c,**override))


def test_native_roster_preserves_disjoint_roles_and_all_new_readers():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import native_roster as r, reinforce
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_79.json').read_text())
    r.validate(cfg)
    assert set(p.split('/')[1] for k,p in cfg['parents'].items() if k!='fullRandG')==set(reinforce.ORDERED_ROWS[77])
    for patch in (dict(rows=['changing']),dict(role='L_s'),dict(parents={}),dict(steps=1),
                  dict(styles=['phaseSpread']),dict(shots=5),dict(models=cfg['models'][:-1])):
        with pytest.raises(ValueError):
            r.validate(dict(cfg,**patch))


def test_native_registration_export_freezes_selected_student_and_seed():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import native_export as e
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_80.json').read_text())
    e.validate(c)
    for patch in (dict(role='V'),dict(role='U_s'),dict(parents={}),dict(steps=1),
                  dict(methods=['E50','pOwn54']),dict(model_seed=2026092702)):
        with pytest.raises(ValueError):
            e.validate(dict(c,**patch))


def test_source_stability_power_and_pair_controls():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import radio_stability as s, radio_neighbors as baseline
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_89.json').read_text())
    s.validate(c)
    for bad in (dict(role='U_s'),dict(positions={}),dict(held=[[0,1]]),dict(arms=s.ARMS[1:]),dict(steps=1)):
        with pytest.raises(ValueError):
            s.validate(dict(c,**bad))
    rng=np.random.default_rng(989)
    v=1.+.1*rng.normal(size=(15,6,45,256))+.08j*rng.normal(size=(15,6,45,256))
    v/=s.rms(v)
    with pytest.raises(ValueError):
        s.make(v,s.DRAW)
    banks=s.make(v[:,:4],s.DRAW)
    assert set(banks)==set(s.PARAMS)
    np.testing.assert_array_equal(banks['phaseSpread'],baseline.make(v[:,:4],s.DRAW)['phaseSpread'])
    for k,n in [(4,8),(6,12)]:
        cell=v[:,:k,5:33].mean(2)
        base=s.direction(cell,s.DRAW,n,'phaseSpread')
        for name,(spread,share) in s.PARAMS.items():
            x=s.direction(cell,s.DRAW,n,name)
            np.testing.assert_allclose(s.rms(x)/s.rms(base),np.sqrt((k+spread)/(k+1)))
            if share:
                assert not np.allclose(x,base*np.sqrt((k+spread)/(k+1)))


def test_matched_registered_conditions_preserve_packet_positions(monkeypatch):
    from experiments.pamf_open_ground import support_channels as c
    shape=(15,6,2,5)
    z=c.assignments(shape,c.DRAW)
    assert z.shape==shape and np.all(np.diff(np.sort(z,axis=-1),axis=-1)>0)
    assert np.array_equal(z,c.assignments(shape,c.DRAW))
    assert not np.array_equal(z,c.assignments(shape,c.DRAW+1))
    n=z.size
    x=np.broadcast_to(np.arange(n,dtype=np.float32)[:,None,None],(n,2,256))
    def fake(arr,ii,rx,day,ids,scene,training_seed):
        assert training_seed==119 and all(ids[k]==k for k in ii)
        return arr[ii]*10+c.SCENES[1:].index(scene)
    monkeypatch.setattr(c,'simulate',fake)
    a=c.process(x,np.zeros(n),np.ones(n),list(range(n)),z,119)
    np.testing.assert_array_equal(a[...,0,0],np.arange(n).reshape(shape)*10+z)
    with pytest.raises(ValueError):
        c.process(x,np.zeros(n),np.ones(n),list(range(n-1)),z,119)
    with pytest.raises(ValueError):
        c.assignments((5,6),c.DRAW)


def test_paired_real_absence_is_not_a_genuine_penalty():
    from experiments.pamf_open_ground import native_rejection as m
    x=torch.randn(882,160,generator=torch.Generator().manual_seed(20270101))
    refs=torch.eye(160)[:6]
    x[:30]=refs.repeat_interleave(5,dim=0)
    x[30:48]=refs.repeat_interleave(3,dim=0)
    x[522:]=torch.eye(160)[6:12].repeat(12,1).repeat_interleave(5,dim=0)
    normal,a=m.objective(x,.45,['joint',.054])
    old,b=m.objective(x,.45,['joint',.054],True)
    torch.testing.assert_close(normal,old)
    torch.testing.assert_close(a,b[:-2])
    assert b[-1]==1
    # Replacing one real slot in all twelve rosters makes that label ambiguous only.
    x[522:].reshape(12,6,5,160)[:,1,:,:]=refs[1]
    x=x.requires_grad_()
    loss,c=m.objective(x,.45,['paired',.054],True)
    assert len(c)==len(m.COLUMNS)+len(m.CHANNEL_COLUMNS)
    torch.testing.assert_close(c[-1],torch.tensor(5/6))
    torch.testing.assert_close(loss,.054*(.25*c[0]+.25*c[-2]+.5*c[3]))
    loss.backward()
    assert x.grad[48:90].abs().sum()==0 and torch.isfinite(x.grad).all()
    with pytest.raises(ValueError):
        m.objective(x,.45,['paired',.054])


def test_registered_channels_fixed_e50_plans():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_90.json').read_text())
    r.validate(c)
    for name in c['rows']:
        assert r.ROW_SEEDS[name]==2026092701 and r.duration(name)==25
        for table in (r.MEMBER,r.EMPIRICAL,r.SCENE_GUARD,r.EXPOSURE):
            assert table[name]==table['joint54_e75']
    for override in (dict(native_rejection={}),dict(measured_seed=11),dict(steps=1),dict(support_channels={}),
                     dict(support_draw=1),dict(row_seeds={}),dict(measured_pairs={}),dict(guard={})):
        with pytest.raises(ValueError):
            r.validate(dict(c,**override))



def test_channel_roster_preserves_disjoint_roles_and_all_new_readers():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import channel_roster as r, reinforce
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_91.json').read_text())
    r.validate(cfg)
    assert set(p.split('/')[1] for k,p in cfg['parents'].items() if k!='joint54')==set(reinforce.ORDERED_ROWS[90])
    for patch in (dict(rows=['changing']),dict(role='L_s'),dict(parents={}),dict(steps=1),
                  dict(styles=['phaseSpread']),dict(shots=5),dict(models=cfg['models'][:-1])):
        with pytest.raises(ValueError):
            r.validate(dict(cfg,**patch))


def test_source_channels_guard_mixed_and_masked_membership_before_score():
    from experiments.pamf_open_ground.source_selection import select
    names=['E50','joint54','dropReal','dropMixed','keep']
    rows=[dict(model=k,readout='native',six_A=65,six_R=62,six_H=h,six_auc=79,six_oscr=65,
               H=52,joint=14,old_loss=10,post_loss=6) for k,h in zip(names,[61,64,68,67,65])]
    styles=[dict(model=k,readout='native',style=v,reference='mixed_support',
                 six_H=63 if k=='dropMixed' else 64) for k in names for v in ('oneTap','independentSpread')]
    masked=[dict(version=k+'_e75',scene='six',readout='native',A=62 if k=='dropReal' else 65,R=67)
            for k in names[1:]]
    assert select(rows,styles,masked)=='keep'
    assert [r['eligible'] for r in rows]==[False,False,False,False,True]
    rows[-1]['post_loss']=7.1
    assert select(rows,styles,masked)=='dropReal'
    assert not any(r['eligible'] for r in rows)
    with pytest.raises(ValueError):
        select(rows,styles[1:],masked)
    with pytest.raises(ValueError):
        select(rows,styles,masked+[dict(masked[0],scene='target')])



def test_channel_registration_export_freezes_selected_student_and_seed():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import channel_export as e
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_92.json').read_text())
    e.validate(c)
    for patch in (dict(role='V'),dict(role='U_s'),dict(parents={}),dict(steps=1),
                  dict(methods=['E50','pOwn54']),dict(model_seed=2026092702)):
        with pytest.raises(ValueError):
            e.validate(dict(c,**patch))


def test_fixed_parent_protects_only_off_diagonal_separation_and_native_orientation():
    from experiments.pamf_open_ground import parent_geometry as guard
    p=torch.eye(160)[:6]
    parent=torch.cat((p.repeat_interleave(5,dim=0),p.repeat_interleave(3,dim=0)))
    same,stats=guard.objective(parent,parent,guard.PLANS['both54'])
    assert same==0 and stats[2]==1 and stats[0]==1 and len(stats)==len(guard.COLUMNS)
    rot=parent.roll(8,dims=1)
    loss,rotated=guard.objective(rot,parent,guard.PLANS['axis54'])
    torch.testing.assert_close(loss,torch.tensor(.54))
    assert rotated[5]==0 and rotated[6]==1
    # A common offset decreases all different-identity angular distances from 1 to .25.
    x=parent.clone()
    x[:,100]=3**.5
    x.requires_grad_()
    loss,reduced=guard.objective(x,parent,guard.PLANS['space54'])
    torch.testing.assert_close(reduced[3],torch.tensor(.25))
    torch.testing.assert_close(loss,torch.tensor(.054*80*.5))
    loss.backward()
    assert (x.grad.norm(dim=1)>0).all() and torch.isfinite(x.grad).all()
    for a,b in [(x[:-1],parent),(x,x),(x,parent.repeat(2,1))]:
        with pytest.raises(ValueError):
            guard.objective(a,b,guard.PLANS['space54'])


def test_teacher_requires_frozen_encoder_and_same_l_layout():
    from experiments.pamf_open_ground import parent_geometry as g
    class Encoder(torch.nn.Linear):
        def features(self,x):
            return self(x[:,0,:])
    teacher=Encoder(256,160)
    with pytest.raises(ValueError):
        g.Teacher(teacher.eval(),g.PLANS['space54'])
    fixed=g.Teacher(teacher.requires_grad_(False),g.PLANS['both18'])
    x=torch.randn(48,2,256,requires_grad=True)
    z=torch.randn(48,160,requires_grad=True)
    value,stats=fixed.loss(x,z)
    value.backward()
    assert x.grad is None and teacher.weight.grad is None and not stats.requires_grad and z.grad.norm()>0
    with pytest.raises(ValueError):
        fixed.loss(x.repeat(2,1,1),z)
    with pytest.raises(ValueError):
        g.Teacher(teacher.train(),g.PLANS['space18'])


def test_geometry_continuations_fork_e50_on_source_only():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r, parent_geometry as g
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_95.json').read_text())
    r.validate(c)
    for name in c['rows']:
        assert r.ROW_SEEDS[name]==2026092701 and r.duration(name)==25
        for table in (r.MEMBER,r.EMPIRICAL,r.PAIRED_RADIOS,r.NATIVE_REJECTION,r.MIXED_TRAINING,r.EXPOSURE):
            assert table[name]==table[g.BASE+'_e75']
    for patch in (dict(geometry={}),dict(geometry_base='other'),dict(support_channels={}),
                  dict(source_run='other'),dict(steps=1),dict(epochs=1),dict(native_rejection={})):
        with pytest.raises(ValueError):
            r.validate(dict(c,**patch))



def test_geometry_roster_preserves_disjoint_roles_and_all_new_readers():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import geometry_roster as r, reinforce
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_96.json').read_text())
    r.validate(cfg)
    assert set(p.split('/')[1] for k,p in cfg['parents'].items() if k!='sOnly')==set(reinforce.ORDERED_ROWS[95])
    for patch in (dict(rows=['changing']),dict(role='L_s'),dict(parents={}),dict(steps=1),
                  dict(styles=['phaseSpread']),dict(shots=5),dict(models=cfg['models'][:-1])):
        with pytest.raises(ValueError):
            r.validate(dict(cfg,**patch))

def test_geometry_requires_l_threshold_recovery_and_real_role_guards():
    from experiments.pamf_open_ground.source_selection import select_geometry
    names=['E50','sOnly','best','closer','closest']
    rows=[dict(model=k,readout='native',six_A=67,six_R=67,six_H=h,six_auc=79,six_oscr=65,
               H=52,joint=14,old_loss=10,post_loss=6) for k,h in zip(names,[61,64,68,67,65])]
    styles=[dict(model=k,readout='native',style=v,reference='mixed_support',
                 six_H=64.) for k in names for v in ('oneTap','independentSpread')]
    masked=[dict(version=k+'_e75',scene='six',readout='native',A=65.,R=67.)for k in names[1:]]
    tau=dict(zip(names,[.95,.99,.985,.974,.96]))
    assert select_geometry(rows,styles,masked,tau)=='closer'
    assert [r['eligible']for r in rows]==[False,False,False,True,True]
    rows[3]['post_loss']=8
    assert select_geometry(rows,styles,masked,tau)=='closest'
    rows[4]['old_loss']=12
    assert select_geometry(rows,styles,masked,tau)=='closer'
    assert not any(r['eligible'] for r in rows)
    tau.update(closer=.988,closest=.982)
    assert select_geometry(rows,styles,masked,tau)=='closest'
    with pytest.raises(ValueError):
        select_geometry(rows,styles,masked,dict(tau,E50=.99))
    with pytest.raises(ValueError):
        select_geometry(rows,styles,masked,dict(tau,sOnly=float('nan')))



def test_geometry_registration_export_freezes_selected_student_and_seed():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import geometry_export as e
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_97.json').read_text())
    e.validate(c)
    for patch in (dict(role='V'),dict(role='U_s'),dict(parents={}),dict(steps=1),
                  dict(methods=['E50','pOwn54']),dict(model_seed=2026092702)):
        with pytest.raises(ValueError):
            e.validate(dict(c,**patch))


def test_matched_continuation_controls_are_frozen_native_and_only_from_source(monkeypatch):
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import matched_controls as m
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_100.json').read_text())
    m.validate(cfg)
    for patch in (dict(readout='open'),dict(roles={}),dict(seeds={}),dict(parents={}),dict(role='U_s'),
                  dict(steps=1),dict(stages=[6]),dict(shots=10),dict(devices=['cpu'])):
        with pytest.raises(ValueError):
            m.validate(dict(cfg,**patch))
    def frozen(folder,source,seed,c):
        values={'native':.95}
        if folder.name in ('mix0_e75','ex432_e75'):
            values['open']=.91
        return dict(initial_tau=.93,thresholds=values)
    monkeypatch.setattr(m.audit,'inspect',frozen)
    paths=m.audit.source_loader(Path('.'),Path('E50'),{},.93,m.PARENTS,native_only=True)
    assert list(paths)==m.MODELS and all(set(q['thresholds'])=={'native'} for q in paths.values())
    with pytest.raises(ValueError):
        m.audit.source_loader(Path('.'),Path('E50'),{},.93,m.PARENTS)
    with pytest.raises(ValueError):
        m.audit.source_loader(Path('.'),Path('E50'),{},.95,m.PARENTS,native_only=True)


def test_same_receiver_blocks_donors_and_held_days():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import same_receiver as rx
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_105.json').read_text())
    rx.validate(cfg)
    for p in (dict(role='U_s'),dict(readout='open'),dict(shots=[5]),dict(conditions=[]),
              dict(steps=1),dict(models=['E50']),dict(parents={})):
        with pytest.raises(ValueError):
            rx.validate(dict(cfg,**p))
    q,same,other=rx.layout()
    assert len(q)==30 and other.shape==(30,4)
    assert (same//3==q//3).all() and (same%3!=q%3).all()
    assert (other//3!=q[:,None]//3).all() and (other%3==same[:,None]%3).all()
    assert np.all(np.diff(np.sort(other,axis=1),axis=1)>0)
    d,labels,scenes=rx.draw()
    assert d.min()>=0 and d.max()<912 and labels.shape==(3,30)
    assert len(np.unique(labels))==90 and np.all(np.diff(np.sort(d.reshape(45,-1),axis=1),axis=1)>0)
    assert np.all(scenes[...,20:]==np.arange(6))
    assert all(((scenes[...,:20]==j).sum(-1)>=3).all()for j in range(6))


def test_same_receiver_real_mask_and_support_source():
    from experiments.pamf_open_ground import same_receiver as rx
    design=np.eye(160,dtype=np.float32)
    values=np.broadcast_to(design[None,None,:36,None,:],(15,3,36,26,160)).copy()
    clean=values[:,:,:,:20].copy()
    def feature_bank():
        return np.concatenate([clean.reshape(-1,160),values.reshape(-1,160)])
    rows=list(rx.panels(feature_bank(),'mixed_support'))
    assert len(rows)==17 and set(x[0]for x in rows)==set(rx.CONDITIONS)
    same=rows[0][2]
    assert all(x==1 for x in (rx.real_mask(same,.75)[k]for k in ('masked_A','masked_R','masked_H')))
    assert all(x['A']==x['R']==1. for x in rx.prev.metrics(same,.75))
    clean[:3,:,:,:20]=np.roll(clean[:3,:,:,:20],1,axis=2)
    parts=list(rx.panels(feature_bank(),'clean_support'))
    # Only the gallery of the first receiver is corrupted. Every query stays fixed.
    assert (parts[0][2][:6,:,:,0,:].argmax(-1)!=np.arange(36)[None,None,:]).all()
    assert (parts[0][2][6:,:,:,0,:].argmax(-1)==np.arange(36)[None,None,:]).all()
    other=next(sim for tag,j,sim in parts if tag=='other20' and j==0)
    assert (other[:6,:,:,0,:].argmax(-1)==np.arange(36)[None,None,:]).all()


def test_brepel_pown_l_only_matrix_and_prechannel_contract():
    import copy
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import reinforce as r
    cfg=json.loads(Path("configs/pamf_transfer_108.json").read_text())
    assert len(cfg['rows'])==8 and cfg['rows']==r.ORDERED_ROWS[108]
    assert set(map(tuple,cfg['combination'].values()))=={(p,b) for p in (0,.5,1)
                                                          for b in (0,.5,1) if p or b}
    r.validate(cfg)
    for row in cfg['rows']:
        for t in (r.MEMBER,r.SCENE_GUARD,r.EXPOSURE,r.ROW_SEEDS,r.TRACKED,r.RELATIVE,r.LONG_PLAN):
            assert t[row]==t['pOwn54_e75']
        assert r.parent_name(row)==r.parent_name('brepel_e75')
    for k,value in [('native_tau','V'),('stable_seed',0),('source_run','other')]:
        bad=copy.deepcopy(cfg)
        bad[k]=value
        with pytest.raises(ValueError):
            r.validate(bad)
    for k in ['combination','scene_guard','member','exposure']:
        bad=copy.deepcopy(cfg)
        bad[k][bad['rows'][0]][0]=-1
        with pytest.raises(ValueError):
            r.validate(bad)


def test_brepel_pown_native_reuses_probes_and_rebuilds_only_clean_support():
    from types import SimpleNamespace
    from experiments.pamf_open_ground import brepel_pown as bp,boundary
    class Reader:
        training=False
        def features(self,x):
            assert x.shape==(30,2,256)
            return x[:,0,:160]
    ref=SimpleNamespace(real=torch.randn(6,15,6,2,5,2,256),plan=boundary.plan(6),mask=[False,True])
    for i in range(2):
        x=boundary.pack(ref.real, ref.plan[i])[:,0,:160].clone()
        native=torch.randn(882,160)
        native[30:48]=x[30:]
        if not i:
            native[:30]=x[:30]
        native.requires_grad_()
        cost,stats=bp.native_loss(Reader(),native,ref,i,.28,.5)
        expected=.5*boundary.boundary_loss(x,'brepel',.28)[0]
        assert torch.allclose(cost,expected) and len(stats)==len(bp.COLUMNS)
        cost.backward()
        assert native.grad[30:48].norm()>0 and native.grad[48:].count_nonzero()==0
        assert bool(native.grad[:30].count_nonzero())==(i==0)
    with pytest.raises(ValueError):
        bp.native_loss(Reader(),native,ref,0,None,1)


def test_brepel_pown_labeled_split_and_balanced_rotation():
    from experiments.pamf_open_ground import brepel_pown as bp
    from experiments.pamf_open_ground.virtual import normalize
    rng=torch.Generator().manual_seed(13)
    obs=normalize(torch.ones(15,6,70,256,dtype=torch.complex64)+
                  torch.randn(1,6,1,256,generator=rng,dtype=torch.complex64)*.2+
                  torch.randn(15,6,70,256,generator=rng,dtype=torch.complex64)*.12)
    original=torch.zeros(15,1728,256,dtype=obs.dtype)
    ids=torch.arange(432).expand(5550,-1)
    full,st=bp.stable_profiles(obs,original,.5,ids)
    idx=torch.as_tensor(bp.assignment(.5))
    assert st['stable_per_family']==[144]*6 and np.allclose(st['stable_rms'],np.sqrt(7/5),rtol=1e-5)
    cell=obs.mean(2)
    mu=cell.mean(1,keepdim=True)
    old=mu+.75*(cell[:,torch.arange(1728)%6]-mu)+original
    assert torch.equal(full[:,~idx],old[:,~idx])
    all_new,all_stats=bp.stable_profiles(obs,original,1,ids)
    assert torch.equal(full[:,idx],all_new[:,idx]) and all_stats['stable_visits']==5550*432
    assert all_stats['stable_enrolled']==5550*72 and all(0<=s<=1 for s in st['local_shrink'])
    assert torch.isfinite(full).all() and not torch.equal(full[:,idx],old[:,idx])
    with pytest.raises(ValueError):
        bp.stable_profiles(obs[:,:,:69],original,1,ids)


def test_transfer_waveform_preserves_measured_phase_and_disjoint_roles():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import waveform_transfer as w,radio_neighbors as orig
    c=json.loads(Path('configs/pamf_transfer_126.json').read_text())
    w.validate(c)
    for bad in (dict(role='U_s'),dict(positions={}),dict(held=[[0,1]]),dict(arms=w.ARMS[1:]),dict(epochs=1)):
        with pytest.raises(ValueError):
            w.validate(dict(c,**bad))
    rng=np.random.default_rng(361)
    x=1+.15*rng.normal(size=(15,4,45,256))+.13j*rng.normal(size=(15,4,45,256))
    x=x/w.radio.rms(x)
    center=x[:,:,:6]
    phase=np.exp(.65j)
    for mode in ('Gain','Local'):
        np.testing.assert_allclose(w.transport(center*phase,center,1.02*center,mode),1.02*center*phase)
        np.testing.assert_array_equal(w.transport(center*phase,center,center,mode),center*phase)
    with pytest.raises(ValueError):
        w.make(x[:,:3],w.DRAW)
    a=w.make(x,w.DRAW)
    b=orig.make(x,w.DRAW)
    assert set(w.ARMS)==set(a)|{'real'}
    for k in ('tone','phaseSpread'):
        np.testing.assert_allclose(a[k],b[k],atol=1.e-6)
    v=x.copy()
    v[:,:,:5]=7
    for name,bank in w.make(v,w.DRAW).items():
        np.testing.assert_array_equal(a[name],bank)
        np.testing.assert_allclose(w.radio.rms(bank),1.,rtol=1e-5)
    assert not np.array_equal(a['stable'],a['stableLocal'])


def test_transfer_waveform_matches_eight_arm_stable_profile():
    from experiments.pamf_open_ground import waveform_transfer as w,brepel_pown as b
    rng=np.random.default_rng(715)
    x=1+.17*rng.normal(size=(15,6,70,256))+.1j*rng.normal(size=(15,6,70,256))
    x=(x/w.radio.rms(x)).astype(np.complex64)
    reference=x.mean(2).mean(1,keepdims=True)+w.direction(x,1728,b.SEED,'stable')
    v,stats=b.stable_profiles(torch.from_numpy(x),torch.zeros(15,1728,256,dtype=torch.complex64),
                              1,torch.arange(432).expand(5550,-1))
    np.testing.assert_allclose(v.numpy(),reference,rtol=1.e-4,atol=1.e-5)


def test_combined_export_matches_the_eight_independent_students():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import combined_export as e
    c=json.loads((Path(__file__).parents[1]/'configs/pamf_transfer_109.json').read_text())
    e.validate(c)
    training=json.loads(Path("configs/pamf_transfer_108.json").read_text())
    assert len(e.MODELS)==9 and list(e.PARENTS.values())==[training["run_id"]+"/"+r for r in training["rows"]]
    assert all(v.endswith("/"+k+"_e75") for k,v in e.PARENTS.items())
    for patch in (dict(role='V'),dict(role='U_s'),dict(parents={}),dict(steps=1),
                  dict(methods=['E50','pOwn54']),dict(model_seed=2026092702)):
        with pytest.raises(ValueError):
            e.validate(dict(c,**patch))

def test_field_response_shift_and_held_packet_contract():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import field_profiles as v
    c=json.loads(Path('configs/pamf_transfer_127.json').read_text())
    v.validate(c)
    for patch in (dict(role='U_s'),dict(held=[[1,2]]),dict(positions={}),dict(reference='different'),
                  dict(steps=1),dict(parameters={}),dict(arms=['real'])):
        with pytest.raises(ValueError):
            v.validate(dict(c,**patch))
    rng=np.random.default_rng(117)
    x=1+.17*rng.normal(size=(15,4,45,256))+.13j*rng.normal(size=(15,4,45,256))
    x=x/v.radio.rms(x)
    cell=x[:,:,5:33].mean(2)
    parts=v.components(cell,v.DRAW,8)
    raw=v.variant(parts,[0,0])
    np.testing.assert_array_equal(raw,v.radio_variation.direction(cell,v.DRAW,8,'phaseSpread'))
    u=v.variant(parts,[.5,0])
    np.testing.assert_allclose(v.radio.rms(raw),v.radio.rms(u))
    np.testing.assert_allclose(raw[...,200:],v.variant(parts,[0,.5])[...,200:])
    assert not np.array_equal(raw,u)
    assert len(v.make(x,v.DRAW))==15 and v.ARMS[:2]==['real','phaseSpread']
    with pytest.raises(ValueError):
        v.components(cell[:,:3],v.DRAW,8)
    with pytest.raises(ValueError):
        v.make(x[:,:,:44],v.DRAW)


def test_counterfactual_matrix_keeps_brepel_and_known_teacher_contract():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import counterfactual as c,reinforce as r
    cfg=json.loads(Path('configs/pamf_transfer_128.json').read_text())
    r.validate(cfg)
    assert c.PLANS==cfg['exchange'] and len(cfg['rows'])==8
    assert len(set(tuple((tuple(a),b,z))for a,b,z in c.PLANS.values()))==8
    for m in cfg['rows']:
        assert r.parent_name(m)==r.parent_name('brepel_e75') and cfg['combination'][m]==[0,1]
        for table in (r.MEMBER,r.SCENE_GUARD,r.EXPOSURE,r.TRACKED,r.RELATIVE,r.LONG_PLAN,r.ROW_SEEDS):
            assert table[m]==table['pOwn54_e75']
    for change in (dict(soft_teacher='other'),dict(exchange={}),dict(role_tau='target'),dict(native_tau='V'),
                   dict(counterfactual_draw=0),dict(combination={}),dict(model_seed=0),dict(member={})):
        with pytest.raises(ValueError):
            r.validate(dict(cfg,**change))


def test_counterfactual_complementary_enrollment_and_identity_overlap():
    from experiments.pamf_open_ground.counterfactual import roles
    eye=torch.eye(160)
    x=torch.zeros(882,160)
    x[:30]=eye[:6].repeat_interleave(5,0)
    x[30:48]=eye[:6].repeat_interleave(3,0)
    x[90:162]=eye[6:78]
    x[162:522]=eye[110]
    x[522:]=eye[6:78].repeat_interleave(5,0)
    x.requires_grad_()
    loss,t=roles(x,x[:30],.5,0)
    assert t[3]==t[4]==1
    m=x.detach().clone()
    m[90:162]=eye[:6].repeat(12,1)
    m[522:]=m[90:162].repeat_interleave(5,0)
    cost,details=roles(m,m[:30],.5,0)
    assert details[3]==details[4]==0 and cost>loss
    q=x.detach().clone()
    q[162:522].reshape(12,5,6,160)[:,4]=eye[:6]
    assert roles(q,q[:30],.5,0)[1][2]==t[2]
    assert roles(q,q[:30],.5,1)[1][2]>t[2]
    y=torch.randn_like(x,requires_grad=True)
    loss,stats=roles(y,y[:30],.4,2)
    loss.backward()
    assert stats.shape==(5,) and y.grad.isfinite().all()
    assert all(y.grad[a:b].norm()>0 for a,b in ((0,30),(30,48),(90,162),(162,522),(522,882)))
    assert y.grad[48:90].count_nonzero()==0
    with pytest.raises(ValueError):
        roles(x[:522],x[:30],.5,0)


def test_counterfactual_teacher_only_measured_correct_nomination():
    from experiments.pamf_open_ground import counterfactual as c
    eye=torch.eye(6)
    labels=torch.cat((eye.repeat_interleave(5,0),eye.repeat_interleave(3,0)))
    x=torch.zeros_like(labels,requires_grad=True)
    teacher=labels*8
    teacher[1]=teacher[5]
    cost,detail=c.preserve(x,teacher)
    assert abs(detail[0].item()-47/48)<1.e-6
    cost.backward()
    assert x.grad[1].count_nonzero()==0 and x.grad[0].norm()>0
    with pytest.raises(ValueError):
        c.preserve(x,teacher.requires_grad_())
    with pytest.raises(ValueError):
        c.preserve(x[:30],teacher[:30].detach())


def test_counterfactual_both_arms_clean_and_same_scene_inputs():
    from experiments.pamf_open_ground import counterfactual as c
    from types import SimpleNamespace
    class Model(torch.nn.Module):
        def features(self,x):
            return x[:,0,:160]
        def classify_features(self,x):
            return x[:,:6]
    net=Model().eval()
    ref=SimpleNamespace(real=torch.randn(6,15,6,2,5,2,256),
                        clean=torch.randn(6,15,6,2,5,2,256),plan=c.boundary.plan(6),mask=[True,False])
    for key,plan in c.PLANS.items():
        mix=c.Counterfactual(plan,net if plan[2] else None,ref)
        for step in (0,1):
            z=torch.randn(882,160,requires_grad=True)
            loss,stats=mix.step(net,z,step,.35)
            assert len(stats)==len(c.COLUMNS)
            assert (stats[-1]>0)==bool(plan[2]) and (stats[6]>0)==bool(plan[1])
            if plan[1] or plan[2]:
                loss.backward()
                assert torch.isfinite(z.grad).all() and z.grad[30:48].norm()>0
    with pytest.raises(ValueError):
        c.Counterfactual(c.PLANS['spreadKeep_e75'],None,ref)
    with pytest.raises(ValueError):
        c.Counterfactual(c.PLANS['spreadBase_e75'],net,ref)


def test_counterfactual_can_start_from_fresh_reinforce_import():
    import subprocess
    import sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable,'-B','-c',
                    "from experiments.pamf_open_ground import reinforce as r; "
                    "r.validate(r.read('configs/pamf_transfer_128.json'))"],
                   cwd=root,check=True)


def test_balanced_export_has_all_students_and_no_extra_readout():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import balanced_export as e
    c=json.loads(Path('configs/pamf_transfer_129.json').read_text())
    a=json.loads(Path('configs/pamf_transfer_128.json').read_text())
    e.validate(c)
    assert list(e.PARENTS.values())==[a['run_id']+'/'+r for r in a['rows']]
    for change in (dict(readout='open'),dict(parents={}),dict(methods=['E50']),dict(role='V')):
        with pytest.raises(ValueError):
            e.validate(dict(c,**change))


def test_v_score_recovery_rejects_cross_run_role_and_incomplete_inputs():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import complete_validation as cv
    for n in [140,141]:
        cfg=json.loads(Path(f'configs/pamf_transfer_{n}.json').read_text())
        cv.validate(cfg)
        for patch in (dict(role='target'),dict(parent='other'),dict(epochs=1),dict(rows=cfg['rows'][:-1])):
            with pytest.raises(ValueError):
                cv.validate(dict(cfg,**patch))
        row=cfg['rows'][0]
        pred=dict(row=row,validation_updates=0,views=[[s,1800 if i else 27000] for i,s in enumerate(cv.SCENES)])
        model=dict(row=row,seed=cv.SEED,base=cv.SOURCE_RUN,epoch=75,updates=16650,U_truth_read=False,target_reads=0)
        cv.check_inputs(row,pred,model)
        with pytest.raises(ValueError):
            cv.check_inputs(row,dict(pred,views=pred['views'][:-1]),model)
        for patch in (dict(epoch=74),dict(target_reads=1),dict(U_truth_read=True),dict(row='other')):
            with pytest.raises(ValueError):
                cv.check_inputs(row,pred,dict(model,**patch))


def test_screening_fixed_candidate_and_disjoint_donors():
    from experiments.pamf_open_ground import profile_screen as p
    draws=np.broadcast_to(np.arange(11),(15,80,11))
    extra=p.extra_draws(draws)
    assert extra.shape==(15,80,4) and extra.min()>=11 and extra.max()<420
    assert (np.diff(np.sort(extra,axis=-1),axis=-1)>0).all()
    waves=[torch.full((15,8,2),j)for j in range(4)]
    scores=[torch.zeros(8,6)for _ in range(4)]
    for k,v in enumerate(scores):
        v[k::4,0]=1
    audits=[torch.randn(8,6)for _ in range(4)]
    chosen,log=p.choose(waves,list(zip(scores,audits)),True)
    assert log['picks']==[2,2,2,2] and tuple(chosen.shape)==(15,8,2)
    assert torch.equal(chosen[0,:,0],torch.arange(8)%4)
    assert torch.equal(chosen,p.choose(waves,list(zip(scores,audits[::-1])),True)[0])
    assert p.choose(waves,list(zip(scores,audits)),False)[1]['picks']==[8,0,0,0]


def test_screen_matchability_penalizes_clone_and_unstable_identity():
    from experiments.pamf_open_ground import profile_screen as p
    def unit(z):
        return torch.nn.functional.normalize(z,dim=-1)
    known=torch.eye(10)[:6].expand(15,-1,-1)
    refs=unit(torch.stack([known[0,0],torch.eye(10)[7],known[0,0]+torch.eye(10)[8]*.5]))
    q=refs.clone()
    q[1]=torch.eye(10)[9]
    z=p.evidence(refs.expand(15,-1,-1),q.expand(15,-1,-1),known,.9)
    assert z.shape==(3,6) and z[:,0].argmax().item()==2
    assert z[2,3]==1 and z[0,3]==0 and z[1,3]==0


def test_screen_gradient_probe_does_not_accumulate_or_change_update():
    from experiments.pamf_open_ground import profile_screen as p
    for step in (0,1,111):
        x=torch.randn(882,160,requires_grad=True)
        u=x[30:48].sum()
        v=-2*x[30:48].sum()
        y,s=p.balance(u,v,x,step,1/16)
        assert x.grad is None and s.shape==(6,)
        if step%111==0:
            assert s[2]==1 and abs(s[-1].item()+1.)<1.e-5
        else:
            assert s[2:].sum()==0
        y.backward()
        assert torch.all(x.grad[30:48]==1/16-2) and x.grad[:30].count_nonzero()==0


def test_screen_budget_and_no_target_contract():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import profile_screen as p,reinforce as r
    cfg=json.loads(Path('configs/pamf_transfer_142.json').read_text())
    r.validate(cfg)
    assert len(cfg['rows'])==len(p.PLANS)==8
    for plan in cfg['exchange'].values():
        assert plan[1:]==[0,.25]
    for q in [dict(screen={}),dict(screen_choices=3),dict(screen_seed=3),dict(soft_teacher='query'),
              dict(steps=15),dict(parent_recipe='unknown'),dict(member={}),dict(role_tau='target')]:
        with pytest.raises(ValueError):
            r.validate(dict(cfg,**q))
    with pytest.raises(ValueError):
        p.Screen(p.PLANS[cfg['rows'][0]],torch.nn.Linear(160,160),torch.zeros(6300,160))


def test_screen_release_helper_and_validation_imports():
    import subprocess
    import sys
    from pathlib import Path
    subprocess.run([sys.executable,'-B','-c',
                    "from experiments.pamf_open_ground import reinforce as r; "
                    "from tools.pamf_registration_toggle import panel; "
                    "r.validate(r.read('configs/pamf_transfer_142.json'))"],
                   cwd=Path(__file__).resolve().parents[1],check=True)


def test_profile_export_has_all_students_and_no_extra_readout():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import profile_export as e
    c=json.loads(Path('configs/pamf_transfer_143.json').read_text())
    a=json.loads(Path('configs/pamf_transfer_142.json').read_text())
    e.validate(c)
    assert list(e.PARENTS.values())==[a['run_id']+'/'+r for r in a['rows']]
    for change in (dict(readout='open'),dict(parents={}),dict(methods=['E50']),dict(role='V')):
        with pytest.raises(ValueError):
            e.validate(dict(c,**change))


def test_joint_events_require_rejection_and_success_on_the_same_pair():
    from experiments.pamf_open_ground import profile_screen as p
    known=torch.eye(10)[:6].expand(15,-1,-1)
    probes=torch.stack([torch.eye(10)[0],torch.eye(10)[7],torch.eye(10)[0]*.89+torch.eye(10)[8]*(1-.89**2)**.5])
    probes=probes.expand(15,-1,-1)
    # The clone always matches itself but is ineligible. The two non-clones both flip.
    flip=p.evidence(probes,probes,known,.9,'Flip')
    band=p.evidence(probes,probes,known,.9,'Band')
    assert flip[:,0].tolist()==[0,1,1] and torch.equal(flip[:,0],flip[:,3])
    assert band[0,0]==0 and 0<band[1,0]<band[2,0]<1
    # Disjoint sets of successes must give zero, even when both rates are positive.
    ref=torch.zeros(15,1,10)
    ref[:,:,0]=.96
    ref[:,:,9]=.28
    query=torch.zeros_like(ref)
    query[:,:,0]=.92
    query[:,:,9]=(1-.92**2)**.5
    query[:6]=torch.eye(10)[8]
    z=p.evidence(ref,query,known,.9,'Flip')[0]
    assert z[1]>0 and z[2]>0 and z[0]==z[3]==0


def test_joint_winner_is_an_entire_profile_and_uses_fit_only():
    from experiments.pamf_open_ground import profile_screen as p
    for n in (4,16):
        waves=[j*100+torch.arange(15).reshape(15,1,1).expand(15,3,1) for j in range(n)]
        fit=[torch.zeros(3,6) for _ in range(n)]
        fit[-1][0,0]=1
        fit[2][1,0]=fit[-1][1,0]=.5
        audit=[torch.full((3,6),float(n-j))for j in range(n)]
        x,info=p.choose(waves,list(zip(fit,audit)),'Flip')
        assert torch.equal(x[:,0],waves[-1][:,0]) and torch.equal(x[:,1],waves[2][:,1])
        assert torch.equal(x[:,2],waves[0][:,2])
        assert info['tie_count']==2 and info['all_zero']==1 and sum(info['picks'])==3
        assert abs(info['audit_selected'][0]-(1+n-2+n)/3)<1e-5


def test_joint_source_configuration_and_native_reader_boundaries():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import profile_screen as p, reinforce, joint_export
    c=json.loads(Path('configs/pamf_transfer_152.json').read_text())
    export=json.loads(Path('configs/pamf_transfer_153.json').read_text())
    reinforce.validate(c)
    joint_export.validate(export)
    assert list(joint_export.PARENTS.values())==[c['run_id']+'/'+r for r in c['rows']]
    assert all(p.ALL[k]==c['screen'][k] and p.ALL[k][2]==1/16 for k in c['rows'])
    for changes in (dict(screen_choices=[16]),dict(screen=p.PLANS),dict(soft_teacher='target'),
                    dict(exposure={}),dict(steps=444),dict(role_tau='truth'),dict(combination={})):
        with pytest.raises(ValueError):
            reinforce.validate(dict(c,**changes))
    for changes in (dict(role='V'),dict(methods=['E50']),dict(parents={}),dict(readout='open')):
        with pytest.raises(ValueError):
            joint_export.validate(dict(export,**changes))


def test_conditional_rank_uses_its_own_column_and_largest_impostors():
    from experiments.pamf_open_ground import conditional_rank as m
    x=torch.randn(882,160,generator=torch.Generator().manual_seed(31),requires_grad=True)
    base,stats=m.compare(x,.9,432)
    tail,upper=m.compare(x,.9,22)
    assert upper[1]>stats[1] and tail>base
    tail.backward()
    assert x.grad[48:90].count_nonzero()==x.grad[522:].count_nonzero()==0
    assert x.grad[30:48].norm()>0 and torch.isfinite(x.grad).all()
    negative=x.grad[90:522].norm(dim=1)
    assert 22<=int((negative>0).sum())<=22*6
    # Reordering the three probes within each of the six devices preserves the loss.
    clone=x.detach().clone()
    clone[30:48]=x.detach()[30:48].view(6,3,160).flip(1).flatten(0,1)
    assert torch.allclose(m.compare(clone,.9,22)[0],tail)
    with pytest.raises(ValueError):
        m.compare(x[:522],.9,22)


def test_conditional_rank_guard_protects_correct_teacher_margins():
    from experiments.pamf_open_ground import conditional_rank as m
    y=torch.eye(160)[:6]
    real=torch.cat([y.repeat_interleave(5,0),y.repeat_interleave(3,0)])
    student=torch.cat([real,torch.randn(834,160)])
    a,z=m.compare(student,.95,432,(real,.95))
    assert z[5]==1 and z[8]==0
    student[30]=y[0]+.5*y[1]
    changed=student.requires_grad_()
    loss,v=m.compare(changed,.95,432,(real,.95))
    assert v[6]>0 and v[7]>0 and v[8]>0 and loss>a
    loss.backward()
    assert torch.isfinite(changed.grad).all()
    with pytest.raises(ValueError):
        m.compare(student,.95,432,(real.requires_grad_(),.95))


def test_conditional_rank_plan_cannot_change_teacher_or_eligibility():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import reinforce as r, conditional_rank as m, rank_export
    c=json.loads(Path('configs/pamf_transfer_162.json').read_text())
    e=json.loads(Path('configs/pamf_transfer_163.json').read_text())
    r.validate(c)
    rank_export.validate(e)
    assert not set(c['rows']).intersection(r.EMPIRICAL)
    assert all(set(c['rows']).isdisjoint(group) for n,group in r.ORDERED_ROWS.items() if n!=162)
    assert list(rank_export.PARENTS.values())==[c['run_id']+'/'+name for name in c['rows']]
    for q in [dict(rank_teacher='query'),dict(rank_plan={}),dict(rank_coefficients=[1]),
              dict(screen_choices=[4]),dict(soft_teacher='query'),dict(steps=600),dict(exposure={})]:
        with pytest.raises(ValueError):
            r.validate(dict(c,**q))
    with pytest.raises(ValueError):
        m.Episode([432,True],None,None)
    for q in [dict(role='V'),dict(parents={}),dict(readout='open')]:
        with pytest.raises(ValueError):
            rank_export.validate(dict(e,**q))


def test_switch_withdraws_only_the_current_identity_and_keeps_ties_out():
    from experiments.pamf_open_ground import matched_switch as sw
    gallery=torch.eye(12).expand(2,-1,-1).clone()
    labels=torch.tensor([0,0,5,6,11])
    q=gallery[:,labels]
    y,success=sw.paired(q,gallery,labels,.9,True)
    assert success.tolist()==[1.,1.,1.]
    gallery[:,2]=gallery[:,6]
    loss,s=sw.paired(q,gallery,labels,.9,True)
    assert torch.allclose(s,torch.full((3,),.8)) and loss>y
    # A positive can rank first but miss its threshold. Joint supervision must see it.
    q=torch.tensor([[[.6,.05]]])
    g=torch.eye(2)[None]
    rank,z=sw.paired(q,g,torch.tensor([0]),.8,False)
    gate,_=sw.paired(q,g,torch.tensor([0]),.8,True)
    assert z.tolist()==[0.,1.,0.] and gate>rank


def test_matched_switch_gradients_and_reference_selection():
    from experiments.pamf_open_ground import matched_switch as sw, membership
    x=torch.randn(882,160,generator=torch.Generator().manual_seed(5413),requires_grad=True)
    loss,stats=sw.objective(x,.2,[True,True])
    assert len(stats)==len(sw.COLUMNS)
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad[48:90].abs().sum()==0
    assert all(x.grad[a:b].norm()>0 for a,b in [(0,30),(30,48),(90,162),(162,522),(522,882)])
    bank=object.__new__(membership.Bank)
    bank.enabled=True
    bank.plan=[(1,1,0),(2,0,1)]
    bank.mask=[True,False]
    bank.ids=torch.arange(432).expand(2,-1)
    bank.queries=torch.zeros(3,2,432,1,1).expand(-1,-1,-1,2,256)
    bank.mixed=None
    bank.support=torch.ones(2,72,5,1,1).expand(-1,-1,-1,2,256)
    bank.same_scene=torch.arange(3.).reshape(3,1,1,1,1,1).expand(-1,2,72,5,2,256)
    assert (bank.batch(0)[432:]==1).all() and (bank.batch(1)[432:]==2).all()
    assert (bank.batch(0)[:432]==bank.batch(1)[:432]).all()


def test_matched_switch_source_only_plan_and_export():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import reinforce as r, switch_export as ex, matched_switch as sw
    c=json.loads(Path('configs/pamf_transfer_172.json').read_text())
    r.validate(c)
    e=json.loads(Path('configs/pamf_transfer_173.json').read_text())
    ex.validate(e)
    assert list(ex.PARENTS.values())==[c['run_id']+'/'+row for row in c['rows']]
    assert all(set(c['rows']).isdisjoint(group) for n,group in r.ORDERED_ROWS.items() if n!=172)
    for q in [dict(screen={}),dict(switch_plan={}),dict(switch_coefficients=[0]),dict(virtual_support_seed=0),
              dict(screen_seed=4),dict(soft_teacher='V'),dict(exposure={}),dict(steps=222)]:
        with pytest.raises(ValueError):
            r.validate(dict(c,**q))
    with pytest.raises(ValueError):
        ex.validate(dict(e,role='query'))
    with pytest.raises(ValueError):
        sw.support_bank(torch.zeros(1),(np.zeros(27000),np.zeros((15,6,300)),[],[],[]),None,0)


def test_ground_challenge_roles_and_waveforms_are_isolated():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import ground_challenge as a
    from tools.pamf_family_toggle import measure
    q=json.loads(Path('configs/pamf_transfer_182.json').read_text())
    a.validate(q)
    assert len(q['models'])==21 and len(set(q['parents'].values()))==20
    for change in [dict(role='L_s'),dict(positions=[20,110]),dict(parents={}),dict(readout='open'),
                   dict(epochs=1),dict(populations=[1]),dict(models=['E50'])]:
        with pytest.raises(ValueError):
            a.validate(dict(q,**change))
    o=np.arange(27000).reshape(15,6,300)
    center,genuine,pool,shuffle=a.positions(o)
    assert len(np.unique(np.concatenate([z.ravel() for z in (center,genuine,pool)])))==16200
    assert np.array_equal(np.sort(pool,axis=-1),o[:,:,200:290].reshape(15,540))
    with pytest.raises(ValueError):
        a.positions(o[:,:,:70])
    k,d=a.memory()
    assert d.shape==(90,len(k)) and np.isfinite(d).all() and np.allclose(np.linalg.norm(d,axis=1),1)


def test_ground_challenge_scorer_preserves_switch_partitions(tmp_path,monkeypatch):
    from experiments.pamf_open_ground import ground_challenge as a
    rng=np.random.default_rng(777)
    monkeypatch.setattr(a,'PARENTS',{})
    monkeypatch.setattr(a,'POPS',[a.POPS[0]])
    monkeypatch.setattr(a,'PANELS',['tone'])
    monkeypatch.setattr(a,'output',lambda _:tmp_path)
    meta=dict(row='demo',models={'E50':{'thresholds':{'native':.6}}},panels=a.PANELS,draw=a.DRAW,
              populations=a.POPS,updates=0,V_updates=0,U_reads=0,target_reads=0)
    a.write(tmp_path/'freeze.json',meta)
    a.write(tmp_path/'predicted.json',dict(meta,models=['E50']))
    for tag,n in [('measured',7*15*6*20),('tone',7*15*90*6),('analytic',6*36*11)]:
        np.save(tmp_path/f'E50_{tag}.npy',rng.standard_normal((n,160),dtype=np.float32))
    a.score('demo')
    done=a.read(tmp_path/'complete.json')
    assert len(done['results'])==13 and len(done['simulation'])==1
    for v in done['results']:
        for col in ['real','proxy']:
            assert abs(sum(v[col][k] for k in ['replacement','distractor','low','high','switch'])-100)<1e-6


def test_many_radio_matches_own_support_in_both_directions():
    from experiments.pamf_open_ground import many_radio as a
    v=torch.eye(160)
    z=torch.cat((v[72:78].repeat_interleave(5,0),v[72:78].repeat_interleave(3,0),
                 v[78:120],v[:72],v[80:140].repeat(6,1),v[:72].repeat_interleave(5,0)))
    for plan in ([False,False],[True,False],[False,True],[True,True]):
        good,detail=a.objective(z,plan)
        assert len(detail)==len(a.COLUMNS) and detail[2:4].tolist()==[1.,1.]
        swapped=z.clone()
        swapped[90:162]=z[90:162].roll(1,dims=0)
        bad,other=a.objective(swapped,plan)
        assert bad>good and other[2:4].tolist()==[0.,0.]
        # The 360 outsiders should affect only the reference-to-probe direction.
        wrong=z.clone()
        wrong[162:234]=v[:72]
        cost,seen=a.objective(wrong,plan)
        assert cost>good and seen[2:4].tolist()==[1.,0.] and seen[0]==detail[0]
        assert seen[1]>detail[1]
        if plan[0]:
            # Equal probability on three true queries for each measured support.
            assert torch.isclose(detail[9],torch.tensor(.5*np.log(3),dtype=z.dtype),atol=1.e-5)


def test_many_radio_gradients_and_source_plan():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import many_radio as a, many_export as ex, reinforce as r
    x=torch.randn(882,160,generator=torch.Generator().manual_seed(84),requires_grad=True)
    for plan in ([False,False],[True,True]):
        loss,stats=a.objective(x,plan)
        grad,=torch.autograd.grad(loss,x)
        assert torch.isfinite(grad).all() and grad[48:90].abs().sum()==0
        assert (grad[:48].norm()>0).item()==plan[0] and bool(stats[9]>0)==plan[0]
        assert all(grad[lo:hi].norm()>0 for lo,hi in [(90,162),(162,522),(522,882)])
    c=json.loads(Path('configs/pamf_transfer_184.json').read_text())
    e=json.loads(Path('configs/pamf_transfer_185.json').read_text())
    r.validate(c)
    ex.validate(e)
    assert list(ex.PARENTS.values())==[c['run_id']+'/'+row for row in c['rows']]
    assert all(set(c['rows']).isdisjoint(group) for n,group in r.ORDERED_ROWS.items() if n!=184)
    for change in [dict(screen={}),dict(many_plan={}),dict(many_coefficients=[0]),
                   dict(screen_seed=4),dict(soft_teacher='V'),dict(exposure={}),dict(steps=222)]:
        with pytest.raises(ValueError):
            r.validate(dict(c,**change))
    with pytest.raises(ValueError):
        ex.validate(dict(e,parents={}))
    with pytest.raises(ValueError):
        a.objective(x[:-1],[True,True])


def test_many_challenge_is_same_source_panel_with_only_new_students():
    from pathlib import Path
    import json
    from experiments.pamf_open_ground import many_challenge as m, ground_challenge as a
    c=json.loads(Path('configs/pamf_transfer_194.json').read_text())
    prev=json.loads(Path('configs/pamf_transfer_182.json').read_text())
    m.validate(c)
    assert len(c['models'])==9 and c['models'][1:]==list(m.PARENTS)
    assert all(c[k]==prev[k] for k in ['positions','panels','draw','populations','readout','role'])
    with pytest.raises(ValueError):
        m.validate(prev)
    with pytest.raises(ValueError):
        a.validate(c)
    for q in [dict(parents=prev['parents']),dict(role='L_s'),dict(readout='open'),dict(epochs=1)]:
        with pytest.raises(ValueError):
            m.validate(dict(c,**q))


def test_repeated_donors_preserve_selection_and_support_isolation():
    from experiments.pamf_open_ground import membership as m, profile_screen as ps, repeat_views as r
    first=m.make_draws()
    extra=r.donors(first)
    assert extra.shape==(15,1728,3,11)
    all_slots=np.concatenate((first,ps.extra_draws(first),extra.reshape(15,1728,33)),axis=-1)
    assert all_slots.min()>=0 and all_slots.max()<420 and (np.diff(np.sort(all_slots,axis=-1),axis=2)>0).all()
    copy=first.copy()
    copy[:,:,10]=copy[:,:,0]
    with pytest.raises(ValueError):
        r.donors(copy[:,:8])


def test_repeated_visits_follow_the_device_and_condition():
    from experiments.pamf_open_ground import membership as m, repeat_views as r
    keys=np.array([[6,2],[2,0],[1,6],[2,6],[6,2],[6,0]])
    which,distinct,visits=r.round_robin(keys,7,4)
    assert which.tolist()==[[0,0],[1,0],[0,1],[2,2],[3,3],[0,1]]
    assert distinct==11 and visits==[5,3,2,2]
    with pytest.raises(ValueError):
        r.round_robin(np.array([[1,1]]),2,4)
    bank=object.__new__(m.Bank)
    bank.plan=[(0,1,0)]
    bank.ids=torch.arange(431,-1,-1).view(1,432)
    q=torch.arange(432).view(1,1,1,432)+1000*torch.arange(4).view(4,1,1,1)
    s=torch.arange(432).view(1,1,432)+2000*torch.arange(4).view(4,1,1)
    bank.rotation=(bank.ids%4,(bank.ids[:,:72]+1)%4)
    bank.queries=q[...,None,None].expand(4,1,2,432,2,256)
    bank.support=s[...,None,None,None].expand(4,2,432,5,2,256)
    x=bank.batch(0)
    assert x.shape==(792,2,256) and torch.equal(x[:432,0,0],bank.ids[0]+bank.rotation[0][0]*1000)
    assert torch.equal(x[432:,0,0],(bank.ids[0,:72]+bank.rotation[1][0]*2000).repeat_interleave(5))


def test_repeated_source_matrix_and_frozen_outputs():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import repeat_export as e, repeat_challenge as v, reinforce as r
    c,d,h=[json.loads(Path(f'configs/pamf_transfer_{i}.json').read_text())for i in (196,197,206)]
    r.validate(c)
    e.validate(d)
    v.validate(h)
    assert list(e.PARENTS.values())==[c['run_id']+'/'+row for row in c['rows']]
    assert d['methods']==h['models'] and len(d['methods'])==9
    assert all(set(c['rows']).isdisjoint(other)for n,other in r.ORDERED_ROWS.items() if n!=196)
    for change in [dict(repeat_seed=1),dict(repeat_plan={}),dict(repeat_views=1),dict(screen={}),
                   dict(soft_teacher='V'),dict(exposure={}),dict(steps=222)]:
        with pytest.raises(ValueError):
            r.validate(dict(c,**change))
    with pytest.raises(ValueError):
        e.validate(dict(d,role='V'))
    with pytest.raises(ValueError):
        v.validate(dict(h,role='L_s'))


def test_ground_h_scores_require_correct_identity_and_reject_an_absent_match():
    from experiments.pamf_open_ground import harmonic_open as a
    v=torch.eye(160)
    z=torch.cat((v[72:78].repeat_interleave(5,0),v[72:78].repeat_interleave(3,0),
                 v[78:120],v[:72],v[80:140].repeat(6,1),v[:72].repeat_interleave(5,0)))
    good,r=a.one(z,.6,False)
    assert min(r[:5])>.97 and abs(r[5].item()-2*r[0].item()*r[2].item()/(r[0]+r[2]).item())<1.e-6
    # Each virtual device becomes indistinguishable from the replacement of its own slot.
    tied=z.clone()
    tied[90:162]=v[72:78].repeat(12,1)
    tied[522:]=tied[90:162].repeat_interleave(5,0)
    cost,rt=a.one(tied,.6,True)
    assert cost>good and torch.all(rt[:2]>.97) and torch.all(rt[2:4]<.025)
    # Accepting a wrong label is not a correct acceptance.
    wrong=z.clone()
    wrong[30:48]=wrong[30:48].roll(3,0)
    _,rw=a.one(wrong,.6,False)
    assert rw[0]<.01 and rw[1]>.97
    bg=z.clone()
    bg[162:522]=v[72:78].repeat(60,1)
    _,q=a.one(bg,.6,False)
    assert torch.allclose(q[:4],r[:4]) and q[4]<r[4] and q[5]<r[5]


def test_ground_h_joint_gradients_and_resolution_of_the_accept_reject_tradeoff():
    from experiments.pamf_open_ground import harmonic_open as a
    x,y=torch.tensor(.6,requires_grad=True),torch.tensor(.9,requires_grad=True)
    h=a.harmonic(x,y)
    lo,hi=torch.autograd.grad(h,(x,y))
    assert abs(h.item()-.72)<1e-6 and lo>hi>0
    g=torch.Generator().manual_seed(20270102)
    z=[torch.randn(882,160,generator=g,requires_grad=True)for _ in range(4)]
    obj=a.Objective([True,True])
    obj.tau=[.15,.05,.2]
    loss,stats=obj.compute(z[0],.12,z[1:])
    assert len(stats)==len(a.COLUMNS) and 0<loss and torch.isfinite(stats).all()
    assert torch.isclose(loss,.02*(stats[8]+stats[9]))
    for grad in torch.autograd.grad(loss,z):
        assert torch.isfinite(grad).all() and grad[48:90].norm()==0
        assert all(grad[x:y].norm()>0 for x,y in [(0,30),(30,48),(90,162),(162,522),(522,882)])
    with pytest.raises(ValueError):
        a.one(z[0][:-1],.8,True)


def test_ground_h_source_contract_and_readers():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import harmonic_export as e, harmonic_challenge as v, reinforce as r
    c,d,h=[json.loads(Path(f'configs/pamf_transfer_{i}.json').read_text())for i in (208,209,218)]
    r.validate(c)
    e.validate(d)
    v.validate(h)
    assert list(e.PARENTS.values())==[c['run_id']+'/'+row for row in c['rows']]
    assert d['methods']==h['models'] and len(d['methods'])==9
    assert all(set(c['rows']).isdisjoint(other)for n,other in r.ORDERED_ROWS.items() if n!=208)
    for change in [dict(h_branches=['logits']),dict(h_plan={}),dict(h_coefficients=[0]),dict(screen={}),
                   dict(soft_teacher='V'),dict(track={}),dict(exposure={}),dict(steps=222)]:
        with pytest.raises(ValueError):
            r.validate(dict(c,**change))
    with pytest.raises(ValueError):
        e.validate(dict(d,parents={}))
    with pytest.raises(ValueError):
        v.validate(dict(h,role='L_s'))


def test_ground_h_projection_hooks_work_when_the_training_backbone_returns_a_tensor():
    from types import SimpleNamespace
    from experiments.pamf_open_ground.harmonic_open import Objective, PARTS
    class Training(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.t_proj=torch.nn.Linear(3,160)
            self.f_proj=torch.nn.Linear(3,160)
            self.pa_proj=torch.nn.Linear(3,160)
        def forward(self,x):
            return self.t_proj(x)+self.f_proj(x)+self.pa_proj(x)
    backbone=Training()
    reader=SimpleNamespace(core=SimpleNamespace(id_backbone=backbone))
    obj=Objective([True,True])
    data=torch.randn(7,3)
    value,parts=obj.views(reader,data,lambda:backbone(data))
    assert torch.equal(value,sum(parts))
    assert all(torch.equal(part,getattr(backbone,k)(data)) for k,part in zip(PARTS,parts))
    assert all(not getattr(backbone,k)._forward_hooks for k in PARTS)


def test_twenty_support_donors_and_receivers_are_disjoint_from_queries():
    from experiments.pamf_open_ground import twenty_ground as k, membership, profile_screen, boundary, outsiders
    draws=membership.make_draws()
    plus=k.support_donors(draws)
    reserved=np.concatenate([plus,draws[:,:,5:],profile_screen.extra_draws(draws)],-1)
    assert np.array_equal(plus[:,:,:5],draws[:,:,:5])
    assert reserved.shape==(15,1728,30) and (np.diff(np.sort(reserved,axis=-1),axis=-1)>0).all()
    scenes=k.conditions((15,30,20),k.SEED)
    assert all(np.isin((scenes==sc).sum(2),[3,4]).all()for sc in range(6))
    plan=boundary.plan(5550)
    actual=np.asarray([b for _,a,b,*_ in plan])
    for same in [False,True]:
        refs=k.cells(plan,same)
        assert ((refs//3==actual//3)==same).all() and (refs%3!=actual%3).all()
    ids,_=outsiders.design(plan,1728,432)
    selected=ids[:,:72].reshape(5550,12,6)[np.arange(5550),np.arange(5550)%12]
    assert np.bincount(selected.ravel(),minlength=1728).min()>0


def test_twenty_real_and_virtual_registration_gradients_and_alignment():
    from experiments.pamf_open_ground import twenty_ground as k
    eye=torch.eye(160)
    q=torch.cat((eye[72:78].repeat_interleave(5,0),eye[72:78].repeat_interleave(3,0),
                 eye[78:120],eye[:72],eye[80:140].repeat(6,1),eye[:72].repeat_interleave(5,0)))
    for start in [0,24,66]:
        p=torch.cat([eye[72:78],eye[start:start+6]]).repeat_interleave(20,0)
        loss,metrics=k.objective(q,p,start,.6)
        assert len(metrics)==len(k.COLUMNS) and metrics[:-1].min()>.97
        bad,other=k.objective(q,p,(start+6)%72,.6)
        assert bad>loss and other[6]<.01 and other[0]>.97
    g=torch.Generator().manual_seed(611)
    z=torch.randn(882,160,generator=g,requires_grad=True)
    y=torch.randn(240,160,generator=g,requires_grad=True)
    loss,metrics=k.objective(z,y,24,.18)
    qg,pg=torch.autograd.grad(loss,(z,y))
    assert pg[:120].norm()>0 and pg[120:].norm()>0 and qg[30:48].norm()>0 and qg[90:522].norm()>0
    assert qg[:30].norm()==qg[48:90].norm()==qg[522:].norm()==0
    assert torch.isfinite(metrics).all()
    with pytest.raises(ValueError):
        k.objective(z,y[:-1],0,.18)


def test_twenty_ground_source_matrix_and_frozen_outputs():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import twenty_export as e, twenty_challenge as v, reinforce as r
    c,d,h=[json.loads(Path(f'configs/pamf_transfer_{i}.json').read_text())for i in (220,221,230)]
    r.validate(c)
    e.validate(d)
    v.validate(h)
    assert list(e.PARENTS.values())==[c['run_id']+'/'+row for row in c['rows']]
    assert d['methods']==h['models'] and len(d['methods'])==9
    assert all(set(c['rows']).isdisjoint(other)for n,other in r.ORDERED_ROWS.items() if n!=220)
    for change in [dict(twenty_seed=1),dict(twenty_donor_seed=1),dict(twenty_plan={}),dict(twenty_coefficients=[]),
                   dict(screen={}),dict(soft_teacher='V'),dict(exposure={}),dict(steps=222)]:
        with pytest.raises(ValueError):
            r.validate(dict(c,**change))
    with pytest.raises(ValueError):
        e.validate(dict(d,parents={}))
    with pytest.raises(ValueError):
        v.validate(dict(h,role='L_s'))


def test_stage_harmonic_only_the_current_prefix_can_compete():
    from experiments.pamf_open_ground import stage_harmonic as h
    s=torch.zeros(450,26)
    s[:18,:6]=torch.eye(6).repeat_interleave(3,0)
    s[18:38,6:]=torch.eye(20)
    base,ok=h.stage_loss(s,.6,True)
    assert len(ok)==len(h.COLUMNS) and ok[:18].min()>.95
    # The last new identity has strong similarity to an existing one before joining.
    pre=s.clone()
    pre[37,0]=.96
    bad,stats=h.stage_loss(pre,.6,True)
    assert bad>base and stats[15]<ok[15] and stats[17]<ok[17]
    # A late entry can steal an early device only when the late one is present.
    final=s.clone()
    final[18,-1]=1.
    _,after=h.stage_loss(final,.6,True)
    assert torch.equal(after[:12],ok[:12]) and after[12]<ok[12]
    assert after[15]==ok[15] and after[16]<ok[16]
    false=s.clone()
    false[38:,0]=1.
    _,outsiders=h.stage_loss(false,.6,False)
    assert torch.isclose(outsiders[13],torch.sigmoid(torch.tensor(-4.)))
    assert outsiders[13]<outsiders[1]<ok[1]
    with pytest.raises(ValueError):
        h.stage_loss(s[:,:25],.6,True)


def test_stage_queries_follow_enrollment_and_receive_gradients():
    from types import SimpleNamespace
    from experiments.pamf_open_ground import stage_harmonic as h
    g=torch.Generator().manual_seed(8782)
    z=torch.randn(882,160,generator=g,requires_grad=True)
    class Reader(torch.nn.Module):
        def features(self,x):
            assert not self.training and not torch.is_grad_enabled()
            return x[:,0,:160]
    bank=SimpleNamespace(real=torch.randn(1,6,20,2,256,generator=g),
                         radio=torch.randn(1,432,20,2,256,generator=g),
                         ids=torch.arange(432).repeat(12,1),ref=np.zeros(12,dtype=int))
    x,stats=h.step(bank,Reader().eval(),z,11,.2,True)
    assert list(h.offsets(11))==list(range(66,72))+list(range(14))
    idx=torch.as_tensor(h.offsets(11))
    cat=torch.cat((bank.real[0],bank.radio[0,idx]))
    normalize=torch.nn.functional.normalize
    p=normalize(normalize(cat[:,:,0,:160],dim=-1).mean(1),dim=-1)
    queries=torch.cat([z[30:48],z[156:162],z[90:156],z[162:522]])
    explicit,_=h.stage_loss(normalize(queries,dim=1)@p.T,.2,True)
    assert torch.allclose(x,explicit)
    grad,=torch.autograd.grad(x,z)
    assert torch.isfinite(grad).all() and torch.isfinite(stats).all()
    assert grad[30:48].norm()>0 and grad[90:162].norm()>0 and grad[162:522].norm()>0
    assert grad[:30].norm()==grad[48:90].norm()==grad[522:].norm()==0


def test_stage_ground_sources_and_roster_bindings():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import stage_export as e, stage_challenge as v, reinforce as r
    from experiments.pamf_open_ground import early_roster, later_roster
    x,c,d,h,y=[json.loads(Path(f'configs/pamf_transfer_{i}.json').read_text())for i in (231,232,233,242,243)]
    r.validate(c)
    e.validate(d)
    v.validate(h)
    assert list(e.PARENTS.values())==[c['run_id']+'/'+row for row in c['rows']]
    assert d['methods']==h['models'] and len(d['methods'])==9
    assert all(set(c['rows']).isdisjoint(other)for n,other in r.ORDERED_ROWS.items() if n!=232)
    for change in [dict(twenty_seed=1),dict(twenty_donor_seed=1),dict(stage_plan={}),dict(stage_counts=[6]),
                   dict(screen={}),dict(soft_teacher='V'),dict(exposure={}),dict(steps=222)]:
        with pytest.raises(ValueError):
            r.validate(dict(c,**change))
    early_roster.validate(x)
    later_roster.validate(y)
    assert len(x['models'])==19 and len(y['models'])==41 and set(x['models'])&set(y['models'])=={'E50'}
    assert y['models'][-8:]==d['methods'][1:]
    for obj,cfg in [(early_roster,x),(later_roster,y),(v,h)]:
        for w in [dict(role='L_s'),dict(models=[]),dict(parents={}),dict(readout='open')]:
            with pytest.raises(ValueError):
                obj.validate(dict(cfg,**w))
    with pytest.raises(ValueError):
        e.validate(dict(d,role='V'))


def test_blind_residual_metadata_and_donors_are_never_transmitter_truth(tmp_path):
    from experiments.pamf_open_ground import blind_residual as u
    n=56700
    ids=list(range(n))
    cfg={'ids':np.arange(n),'rx_i':np.repeat([1,3,4,6,8],3*3780),
         'day_i':np.tile(np.repeat([1,2,3],3780),5),
         **{f:np.arange(n)for f in ('domain','eq_i','sig_i','base_index')}}
    p=tmp_path/'meta.npz'
    np.savez(p,**cfg)
    with np.load(p,allow_pickle=False)as m:
        cells=u.blind_metadata(m,ids)
        assert np.array_equal(cells,np.repeat(np.arange(15),3780))
        with pytest.raises(ValueError):
            u.blind_metadata(m,ids[::-1])
    np.savez(p,**cfg,y=np.zeros(n))
    with np.load(p,allow_pickle=False)as m:
        with pytest.raises(ValueError):
            u.blind_metadata(m,ids)
    pseudo=np.tile(np.arange(6),9450)
    prob=np.ones(n)
    prob[::7]=.9
    bank,counts=u.group_pool(cells,pseudo,prob)
    assert sum(counts)==(prob>=.95).sum() and np.unique(bank).size==bank.size and (prob[bank]>=.95).all()
    assert np.all(cells[bank]==np.arange(15)[:,None,None,None])
    slots=np.stack([np.random.default_rng(k).choice(420,26,replace=False)for k in range(15*50)]).reshape(15,50,26)
    a,b=u.remap(bank,slots)
    assert np.all(pseudo[a]==slots//70) and np.all(pseudo[b]==pseudo[a])
    assert np.all(cells[a]==np.arange(15)[:,None,None]) and np.all(cells[b]==cells[a])
    assert np.all(np.diff(np.sort(np.concatenate([a,b],axis=-1),axis=-1),axis=-1)>0)
    slots[0,0,6]=slots[0,0,0]
    with pytest.raises(ValueError):
        u.remap(bank,slots)
    with pytest.raises(ValueError):
        u.group_pool(cells,pseudo,np.zeros(n))


def test_blind_residual_plan_keeps_the_five_prefix_controls():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import noise_export as e, noise_challenge as v, noise_roster as a, reinforce as r
    c,d,h,q=[json.loads(Path(f'configs/pamf_transfer_{i}.json').read_text())for i in (244,245,254,255)]
    r.validate(c)
    e.validate(d)
    v.validate(h)
    a.validate(q)
    assert list(e.PARENTS.values())==[c['run_id']+'/'+row for row in c['rows']]
    assert d['methods']==h['models']==q['models'] and len(d['methods'])==9
    assert all(set(c['rows']).isdisjoint(other)for n,other in r.ORDERED_ROWS.items() if n!=244)
    for change in [dict(noise_seed=0),dict(noise_plan={}),dict(noise_read='V'),dict(noise_gate=.5),
                   dict(stage_plan={}),dict(stage_counts=[6]),dict(screen={}),dict(soft_teacher='V'),dict(steps=222)]:
        with pytest.raises(ValueError):
            r.validate(dict(c,**change))
    for obj,cfg in [(a,q),(v,h)]:
        with pytest.raises(ValueError):
            obj.validate(dict(cfg,role='U_s'))
    with pytest.raises(ValueError):
        e.validate(dict(d,parents={}))


def test_orthogonal_virtual_pairs_keep_hpool_and_receivers():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import fine_export as e, fine_challenge as v, fine_roster as a, reinforce as r
    c,d,h,q=[json.loads(Path(f'configs/pamf_transfer_{i}.json').read_text())for i in (256,257,266,267)]
    r.validate(c)
    e.validate(d)
    v.validate(h)
    a.validate(q)
    assert list(e.PARENTS.values())==[c['run_id']+'/'+row for row in c['rows']]
    assert d['methods']==h['models']==q['models'] and len(d['methods'])==9
    assert all(set(c['rows']).isdisjoint(other)for n,other in r.ORDERED_ROWS.items() if n!=256)
    for change in [dict(fine_plan={}),dict(fine_slope=5),dict(h_plan={}),dict(h_coefficients=[1.]),
                   dict(screen={}),dict(soft_teacher='V'),dict(steps=222)]:
        with pytest.raises(ValueError):
            r.validate(dict(c,**change))
    for obj,cfg in [(a,q),(v,h)]:
        with pytest.raises(ValueError):
            obj.validate(dict(cfg,role='U_s'))
    with pytest.raises(ValueError):
        e.validate(dict(d,parents={}))


def test_orthogonal_virtual_loss_reacts_to_permutation_and_excludes_class_directions():
    from experiments.pamf_open_ground import fine_identity as f
    gen=torch.Generator().manual_seed(256)
    w=torch.randn(6,160,generator=gen,requires_grad=True)
    z=torch.randn(882,160,generator=gen)
    z[522:]=z[90:162].repeat_interleave(5,dim=0)
    z.requires_grad_()
    loss,stats=f.objective(z,w,[True,.01])
    loss.backward()
    assert w.grad is None and not z.grad[:90].any()
    assert 0<stats[8]<1 and stats[2]==stats[3]==1
    assert torch.linalg.norm(z.grad[162:522])>0 and torch.linalg.norm(z.grad[522:])>0
    assert (z.grad@w.detach().T).norm()<1.e-5*z.grad.norm()
    displaced=z.detach().clone()
    displaced[522:]=displaced[522:].roll(5,0)
    assert f.objective(displaced,w,[True,.01])[0]>loss
    shift=torch.randn(882,6,generator=gen)@w.detach()
    assert torch.allclose(f.objective(z.detach()+shift,w,[True,.01])[0],loss,rtol=1e-4)
    full=f.objective(z.detach(),w,[False,.04])
    assert full[1][8]==1 and full[1][2]==1
    with pytest.raises(ValueError):
        f.objective(z[:522],w,[True,.01])


def test_protected_k20_plan_preserves_the_ground_contract():
    import json
    from pathlib import Path
    from experiments.pamf_open_ground import keep_export as e, keep_challenge as v, keep_roster as a, reinforce as r
    c,d,h,q=[json.loads(Path(f'configs/pamf_transfer_{i}.json').read_text())for i in (268,269,278,279)]
    r.validate(c)
    e.validate(d)
    v.validate(h)
    a.validate(q)
    assert list(e.PARENTS.values())==[c['run_id']+'/'+row for row in c['rows']]
    assert d['methods']==h['models']==q['models'] and len(d['methods'])==9
    assert all(set(c['rows']).isdisjoint(other)for n,other in r.ORDERED_ROWS.items() if n!=268)
    for change in [dict(keep_plan={}),dict(keep_coefficients=[0.]),dict(twenty_plan={}),dict(twenty_seed=1),
                   dict(screen={}),dict(soft_teacher='V'),dict(steps=222)]:
        with pytest.raises(ValueError):
            r.validate(dict(c,**change))
    for obj,cfg in [(a,q),(v,h)]:
        with pytest.raises(ValueError):
            obj.validate(dict(cfg,role='U_s'))
    with pytest.raises(ValueError):
        e.validate(dict(d,parents={}))


def test_protected_k20_keeps_only_correct_nominations_and_swaps_one_identity():
    from experiments.pamf_open_ground import keep_correct as k
    basis=torch.eye(160)
    proto=basis[:12]
    support=proto.repeat_interleave(20,dim=0)
    p=torch.cat((proto[:6].repeat_interleave(3,dim=0),proto[6:]))
    q=p.clone()
    q[0]=.6*basis[0]+.8*basis[6]
    q[1]=basis[1]
    q=q[None].requires_grad_()
    loss,stats=k.objective(q,support,.7,[False,False])
    d=dict(zip(k.COLUMNS,stats.tolist()))
    assert d['keep_real_B']==pytest.approx(17/18)
    assert d['keep_real_lost']==pytest.approx(1/18)
    assert d['keep_real_accept']==pytest.approx(16/18)
    assert d['keep_real_reject']==pytest.approx(16/18)
    assert d['keep_virtual_accept']==d['keep_virtual_reject']==1
    loss.backward()
    assert q.grad[0,0].norm()>0 and q.grad[0,1].norm()==0
    pair,_=k.objective(q.detach(),support,.7,[False,True])
    assert pair>loss and pair.item()==pytest.approx(loss.item()+.01*d['keep_absent'])
    phase,_=k.objective(q.detach().repeat(8,1,1),support,.7,[True,True])
    assert torch.allclose(pair,phase)
    iq=torch.randn(24,2,256)
    rot=k.rotations(iq).view(7,24,2,256)
    assert torch.allclose(iq.square().sum(1).expand(7,-1,-1),rot.square().sum(2),atol=2e-6)
    assert torch.allclose(rot[1,:,0],-iq[:,1],atol=1e-6)
    with pytest.raises(ValueError):
        k.objective(q.detach(),support,.7,[True,True])
    with pytest.raises(ValueError):
        k.objective(q.detach(),support[:120],.7,[False,False])
