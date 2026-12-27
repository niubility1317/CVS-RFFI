from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_confirm as c
from experiments.pamf_phase2_practical import scalr_shared_run as run
from experiments.pamf_phase2_practical.scalr_raw_handoff import candidates
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


@pytest.mark.parametrize('primary,arms',[('renew',c.RENEW_ARMS),('accord',c.ACCORD_ARMS),('reconcile',c.RECONCILE_ARMS),('contrast',c.CONTRAST_ARMS),('align',c.ALIGN_ARMS),('neighbor',c.NEIGHBOR_ARMS),('revisit',c.REVISIT_ARMS)])
def test_matched_raw_only(primary,arms):
    root=Path(__file__).resolve().parents[1]/'configs'
    load=lambda key:json.loads((root/f'pamf_phase2_scalr_{key}_20261227.json').read_text())
    for suffix in ('','fresh_'):
        cfg=json.loads((root/f'pamf_phase2_scalr_{suffix}{primary}_20261227.json').read_text())
        ref=load(suffix+{'revisit':'neighbor','neighbor':'align','align':'reconcile','contrast':'reconcile','reconcile':'accord'}.get(primary,'concord'))
        assert cfg['reference_run']==ref['run_id'] and cfg['units']==ref['units']
        c.check_plan(cfg)
        assert run.arms(cfg)==arms and len(arms)=={'revisit':77,'neighbor':65,'align':53,'contrast':53,'reconcile':46}.get(primary,39)
        for change in [dict(paths=['S1Q1']),dict(restoration=True),dict(shots=10),dict(seed=0),
                       dict(reference_run='other'),dict(committee_support='other'),dict(primary='periodic')]:
            with pytest.raises(ValueError):
                c.check_plan(dict(cfg,**change))


def test_conserved_transfer_and_unchanged_earlier_controls():
    from experiments.pamf_phase2_practical.scalr_shared_score import transfer_rows,cohort_rows
    y=np.tile(np.arange(26),2)
    for arms in (c.PRISM_ARMS,c.RENEW_ARMS,c.ACCORD_ARMS,c.RECONCILE_ARMS,c.CONTRAST_ARMS,c.ALIGN_ARMS,c.NEIGHBOR_ARMS,c.REVISIT_ARMS):
        t={k:y.copy() for k in arms}
        s={k:y%6 for k in arms}
        key='revisit' if arms==c.REVISIT_ARMS else 'neighbor' if arms==c.NEIGHBOR_ARMS else 'align' if arms==c.ALIGN_ARMS else 'contrast' if arms==c.CONTRAST_ARMS else 'reconcile' if arms==c.RECONCILE_ARMS else 'accord' if arms==c.ACCORD_ARMS else 'renew' if arms==c.RENEW_ARMS else 'prism'
        t[key][0]=20
        t[key][1]=s[key][1]=2
        contrast={'revisit':'revision90','neighbor':'retrieval','align':'alignment','contrast':'residual_pair','reconcile':'risk','renew':'renewal','accord':'verified','prism':'branches'}[key]
        a={r['contrast']:r for r in transfer_rows({},t,s,y)}
        assert a[contrast]['net']==pytest.approx(-100/6)
        assert a[contrast]['rank']==pytest.approx(-100/12)
        assert sum(r['to_arriving'] for r in cohort_rows(dict(n=20),t,y,16))==1


def test_disjoint_margin_and_winner_agreement():
    rng=np.random.default_rng(78)
    prev,base=rng.normal(size=(500,11)),rng.normal(size=(500,6))
    z,l,j,a,b=rng.normal(size=(5,500,16))
    teacher=rng.uniform(size=(500,6))
    ph=rng.normal(size=(2,500,16))
    d=rng.uniform(size=(4,500,16))
    pamf=rng.uniform(size=(500,16))
    args=(prev,base,base.argmax(1),z,l,ph,j,teacher,a,b,d,pamf)
    out=c.renew.advance(*args,'renew')
    rank=c.renew.advance(*args,'renew_rank')
    np.testing.assert_allclose(c.renew.loc.center(out[:,:6]),c.renew.loc.center(base+a[:,:6]+b[:,:6]))
    np.testing.assert_allclose(out[:,11:],rank[:,11:])
    diff=out[:,:11]-rank[:,:11]
    assert np.ptp(diff,axis=1).max()<1e-10 and np.max(abs(diff))<=1
    assert np.max(diff)>0 and np.min(diff)<0
    mismatch=(a+b).argmax(1)!=d[-1].argmin(1)
    np.testing.assert_allclose(diff[mismatch],0)
    for lo,hi in [(6,11),(11,16)]:
        sel=slice(lo,hi)
        plain=c.renew.advance(*args,'renew_old')
        disagree=pamf[:,sel].argmin(1)!=(a+b)[:,sel].argmax(1)
        np.testing.assert_allclose(c.renew.loc.center(out[disagree,sel]),c.renew.loc.center(plain[disagree,sel]))


def test_two_raw_projections_and_bounded_history_shift():
    data=example(84,52,identical=True)
    np.testing.assert_allclose(c.renew.residual_blocks(data),0.)
    rng=np.random.default_rng(84)
    n=360
    scores,mixed,current,a,b=rng.normal(size=(5,n,16))
    d=rng.uniform(size=(n,16))
    args=(11,6,mixed,current,d,current.argmax(1),mixed.argmax(1))
    neutral=np.zeros_like(a)
    np.testing.assert_allclose(c.renew.refine(scores.copy(),*args,(neutral,neutral),'contrast'),scores,atol=1e-12)
    full=c.renew.refine(scores.copy(),*args,(a,b),'contrast')
    gate=c.renew.refine(scores.copy(),*args,(a,b),'contrast_gate')
    delta=(gate-scores)[:,:11]
    assert np.ptp(delta,axis=1).max()<1e-10 and np.max(abs(delta))<=.5+1e-12
    assert delta.min()<0<delta.max()
    np.testing.assert_allclose(full[:,:6],gate[:,:6])
    for part in (slice(6,11),slice(11,16)):
        np.testing.assert_allclose(full[:,part].max(1),gate[:,part].max(1),atol=1e-12)
        assert not np.allclose(full[:,part],gate[:,part])


def test_orthogonal_target_distance_preserves_whitened_uncertainty():
    x=np.random.default_rng(84).normal(size=(20,32))
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    g=x@x.T
    op=c.renew.ex.Geometry.fit(g,np.arange(len(x))//4,embedding_weight=2.)
    white=op.distances(g)[1]
    z=g@op.projection@op.ridge
    expected=((z[:,None]-np.sqrt(2.)*np.eye(5)[None])**2).sum(2)
    np.testing.assert_allclose(c.renew.simplex(op,g,white)**2,white**2+expected)


def test_aligned_embedding_credit_and_group_peaks():
    rng=np.random.default_rng(86)
    scores,mixed,current,z=rng.normal(size=(4,600,16))
    d=rng.uniform(size=(600,16))
    args=(11,6,mixed,current,(z,d))
    gate=c.renew.align_labels(scores.copy(),*args,'align_gate')
    full=c.renew.align_labels(scores.copy(),*args,'align')
    protected=c.renew.align_labels(scores.copy(),*args,'align_guard')
    delta=(gate-scores)[:,:11]
    assert np.ptp(delta,axis=1).max()<1e-10 and np.max(abs(delta))<=1.+1e-12
    assert delta.min()<0<delta.max()
    win=z.argmax(1)
    inc=scores[:,:11].argmax(1)
    same=(win==current.argmax(1))&(inc<6)
    np.testing.assert_allclose(delta[same],0)
    assert np.all(protected[inc<6,:11]>=full[inc<6,:11]-1e-10)
    for part in (slice(0,6),slice(6,11),slice(11,16)):
        np.testing.assert_allclose(full[:,part].max(1),gate[:,part].max(1),atol=1e-12)
        no=(current[:,part].argmax(1)!=mixed[:,part].argmax(1))|(d[:,part].argmin(1)!=mixed[:,part].argmax(1))
        assert no.any() and (~no).any()
        np.testing.assert_allclose(full[no,part],gate[no,part],atol=1e-12)


def test_same_record_product_is_permutation_invariant():
    y=np.array([0,1,0,1])
    raw=np.array([[.95,.72,.1,.4]])
    latent=np.array([[.1,.8,.95,.6]])
    physical,joint=c.renew.near.match(raw,latent,y)
    np.testing.assert_allclose(physical,[[.95,.72]])
    np.testing.assert_allclose(joint,[[.095,.576]])
    assert joint.argmax(1)[0]==1
    order=[2,1,3,0]
    shuffled=c.renew.near.match(raw[:,order],latent[:,order],y[order])
    np.testing.assert_allclose(shuffled,(physical,joint))


def test_excluded_identity_cannot_change_the_phase_estimate():
    from types import SimpleNamespace
    rng=np.random.default_rng(88)
    x=c.renew.core.wave.project(rng.normal(size=(55,2,256)))
    y=np.arange(55)//5
    h=SimpleNamespace(y=y,features={'teacher_probs':np.ones((55,6))})
    def fit(a):
        return c.renew.near.exclusions(h,SimpleNamespace(support=a))
    ref=fit(x)
    z=x.copy()
    z[y==0]=np.roll(z[y==0],12,axis=1)
    changed=fit(z)
    for side in ('old','joint'):
        key=f'near_{side}0'
        for field in ('delays','window','template','width'):
            np.testing.assert_allclose(getattr(ref[key],field),getattr(changed[key],field),atol=1e-12)
    z=x.copy()
    z[y>=6]=np.roll(z[y>=6],8,axis=1)
    arrival=fit(z)
    for fold in (0,1):
        key=f'near_old{fold}'
        np.testing.assert_allclose(ref[key].window,arrival[key].window)
        assert ref[key].width==arrival[key].width


def test_revisit_preserves_group_peaks_and_requires_new_evidence():
    rng=np.random.default_rng(90)
    raw,delta,anchor=rng.normal(size=(3,512,26))
    out=raw.copy()
    c.renew.revisit.correct(out,6,16,delta,anchor)
    np.testing.assert_allclose(out[:,:16].max(1),raw[:,:16].max(1),atol=1e-12)
    np.testing.assert_array_equal(out[:,16:],raw[:,16:])
    old=raw[:,:6].argmax(1)
    later=6+raw[:,6:16].argmax(1)
    leader=delta[:,:16].argmax(1)
    yes=((leader==old)|(leader==later))&(leader!=anchor[:,:16].argmax(1))
    assert yes.any() and (~yes).any()
    np.testing.assert_allclose(out[~yes],raw[~yes],atol=1e-12)
    for sub in (slice(6),slice(6,16)):
        assert np.ptp((out-raw)[:,sub],axis=1).max()<1e-12
    margin=lambda v:v[:,:6].max(1)-v[:,6:16].max(1)
    diff=margin(out)-margin(raw)
    assert np.max(abs(diff))<=1.+1e-12 and diff.min()<0<diff.max()
    scores=raw.copy()
    c.renew.revisit.update(scores,16,6,anchor,[(delta,anchor),(delta,anchor)],'revisit')
    np.testing.assert_allclose(scores,raw,atol=1e-12)
    c.renew.revisit.correct(scores,6,6,delta,anchor)
    np.testing.assert_allclose(scores,raw,atol=1e-12)


def test_physical_stress_folds():
    from tools.scalr_rotate_support import folds
    y=np.arange(130)//5
    ids=np.array([str(i) for i in range(len(y))])
    held=[]
    for (tr,te),(short,same) in zip(folds(y,ids,12),folds(y,ids,12,shots=3),strict=True):
        assert np.array_equal(te,same) and set(short)<set(tr)
        assert not set(tr)&set(te) and np.all(np.bincount(y[short])==3)
        held.extend(te)
    assert sorted(held)==list(range(len(y)))
    with pytest.raises(ValueError):
        list(folds(y,np.repeat('duplicate',130),12,shots=3))


def test_reconcile_only_reverts_a_disputed_old_winner():
    rng=np.random.default_rng(82)
    prev,base=rng.normal(size=(420,11)),rng.normal(size=(420,6))
    z,l,j,a,b=rng.normal(size=(5,420,16))
    ph=rng.normal(size=(2,420,16))
    geom=rng.uniform(size=(4,420,16))
    native=rng.uniform(size=(420,16))
    teacher=rng.uniform(size=(420,6))
    args=(prev,base,base.argmax(1),z,l,ph,j,teacher,a,b,geom,native)
    ref=c.renew.advance(*args,'accord')
    full=c.renew.advance(*args,'reconcile')
    left=base.argmax(1)
    right=ref[:,:6].argmax(1)
    i=np.arange(len(left))
    veto=(teacher[i,left]>teacher[i,right])&((z+ph.mean(0)+j)[:,:6].argmax(1)!=right)
    assert 0<veto.sum()<len(veto)
    np.testing.assert_array_equal(full[:,:6].argmax(1),np.where(veto,left,right))
    rank=c.renew.advance(*args,'reconcile_rank')
    credit=c.renew.advance(*args,'reconcile_credit')
    np.testing.assert_allclose(full[:,11:],ref[:,11:])
    np.testing.assert_allclose(full[~veto],credit[~veto])
    assert np.ptp((full-rank)[:,:11],axis=1).max()<1e-10
    assert abs(full-rank).max()<=1+1e-10
    np.testing.assert_allclose(credit[veto],rank[veto])


def test_additive_nomination_and_exclusive_alternative():
    rng=np.random.default_rng(80)
    prev,base=rng.normal(size=(500,11)),rng.normal(size=(500,6))
    z,l,j,a,b=rng.normal(size=(5,500,16))
    ph=rng.normal(size=(2,500,16))
    d=rng.uniform(size=(4,500,16))
    pamf=rng.uniform(size=(500,16))
    args=(prev,base,base.argmax(1),z,l,ph,j,rng.uniform(size=(500,6)),a,b,d,pamf)
    values=c.renew.advance(*args,'accord')
    ref=c.renew.advance(*args,'renew')
    single=base+a[:,:6]
    winner=ref[:,:6].argmax(1)
    change=(winner!=single.argmax(1))&(winner!=(base+b[:,:6]).argmax(1))&(winner!=d[-1,:,:6].argmin(1))
    assert 0<change.sum()<len(change)
    np.testing.assert_array_equal(values[:,:6].argmax(1),np.where(change,single.argmax(1),winner))
    for lo,hi in [(6,11),(11,16)]:
        sel=slice(lo,hi)
        voter=pamf[:,sel].argmin(1)
        current=(z+ph.mean(0)+j)[:,sel]
        extra=(voter!=(a+b)[:,sel].argmax(1))&(voter==current.argmax(1))
        assert 0<extra.sum()<len(extra)
        expected=ref[:,sel]+c.renew.band.normalize(current)*extra[:,None]
        np.testing.assert_allclose(c.renew.loc.center(values[:,sel]),c.renew.loc.center(expected),atol=1e-10)


@pytest.mark.parametrize('primary,arms',[('renew',c.renew.NAMES),('accord',c.renew.ACCORD),('reconcile',c.renew.RECONCILE),('contrast',c.renew.CONTRAST),('align',c.renew.ALIGN),('neighbor',c.renew.near.NAMES),('revisit',c.renew.revisit.NAMES)])
def test_frozen_prefix_and_single_prediction(tmp_path,primary,arms):
    rng=np.random.default_rng(52)
    f=dict(example(451,130),observed_iq=rng.normal(size=(130,2,256)))
    classes=tuple(map(str,range(26)))
    y=np.repeat(np.arange(26),5)
    ids=np.array([f'obs{i}' for i in range(130)])
    raw=dict(path='S0Q0',version='b',fixed=json.loads(json.dumps(dict(fixed(),ridge=.001))))
    def start(key):
        return c.Registration.start(classes[:6],take(f,slice(0,30)),y[:30],ids[:30],readout=key,**raw)
    state,control=start(primary),start('rephase')
    query=dict(example(712,9),observed_iq=rng.normal(size=(9,2,256)))
    cut=30
    for n in (0,5,10,20):
        end=(6+n)*5
        if n:
            def append(s):
                return s.append(classes[cut//5:end//5],take(f,slice(cut,end)),y[cut:end],ids[cut:end],version=str(n))
            state,control=append(state),append(control)
            state.policies[-1].save(tmp_path/f'resample-{n}.npz')
            state.corrections[-1].save(tmp_path/f'pressure-{n}.npz')
        state.methods[-1].save(tmp_path/f'local-{n}.npz')
        state.waves[-1].save(tmp_path/f'wave-{n}.npz')
        state.frontiers[-1].save(tmp_path/f'{primary}-{n}.npz')
        cut=end
        diag=[]
        batch=c.band_scores(state,query,diagnostics=diag)
        assert set(batch)==set(arms+(primary+'_start',))
        baseline=c.band_scores(control,query)
        if primary=='renew':
            np.testing.assert_array_equal(batch['renew_gate'][:,:6].argmax(1),baseline['rephase'][:,:6].argmax(1))
        if not n:
            np.testing.assert_allclose(batch[primary],baseline['rephase'])
            saved=batch[primary].copy()
        else:
            np.testing.assert_array_equal(batch[primary+'_start'],batch[primary])
            np.testing.assert_array_equal(batch[primary+'_off'][:,:6].argmax(1),saved.argmax(1))
    loaded=c.Registration.load(tmp_path,n=20,readout=primary,policy_dir=tmp_path,
                               correction_dir=tmp_path,wave_dir=tmp_path,budget_dir=tmp_path)
    row=take(query,slice(3,4))
    off=replace(loaded,correct_old=False)
    np.testing.assert_allclose(candidates(off,row)['scores'],batch[primary+'_off'][3],atol=1e-8)
    values=candidates(loaded,row)
    np.testing.assert_allclose(values['scores'],batch[primary][3],atol=1e-8)
    assert values['rejection_enabled'] is False
    assert values['prototype_kind']=='four_view_whitened_ridge_v1'
    np.testing.assert_allclose(values['prototype_distances'],diag[0][c.renew.DISTANCES.index('combined'),3],atol=1e-6)
    winner=values['candidate_order'][0]
    rival=classes.index(values['prototype_rival'])
    assert winner!=rival
    assert values['prototype_gap']==pytest.approx(values['prototype_distances'][rival]-values['prototype_distances'][winner])
    assert values['prototype_separation']>0
    assert len(loaded.frontiers[-1].spaces)==3
    fields=(c.renew.NEIGHBOR_DISTANCES if primary in ('neighbor','revisit') else
            c.renew.CONTRAST_DISTANCES if primary in ('contrast','align') else c.renew.DISTANCES)
    assert len(diag[0])==len(fields)
    assert not np.allclose(diag[0][-1],diag[0][-2])
    np.testing.assert_allclose(values['native_distances'],diag[0][fields.index('native'),3],atol=1e-6)
    if primary in ('neighbor','revisit'):
        d=values['neighbor_distances']
        challenger=classes.index(values['neighbor_rival'])
        np.testing.assert_allclose(d,diag[0][fields.index('joint_neighbor'),3],atol=1e-6)
        assert challenger!=winner and values['neighbor_gap']==pytest.approx(d[challenger]-d[winner])
        held=c.renew.near.exclusions(loaded.methods[-1],loaded.waves[-1])
        with_batch=c.renew.near.excluded_scores(loaded.methods[-1],held,query)
        direct=c.renew.near.excluded_scores(loaded.methods[-1],held,row)
        assert set(with_batch)==set(c.renew.near.HELD)
        for name in with_batch:
            np.testing.assert_allclose(direct[name][0],with_batch[name][3],atol=1e-8)
    if primary=='revisit':
        narrow=c.renew.revisit.excluded_scores(held,loaded.waves[-1].support,query)
        single=c.renew.revisit.excluded_scores(held,loaded.waves[-1].support,row)
        assert set(narrow)==set(c.renew.revisit.HELD)
        for key in narrow:
            np.testing.assert_allclose(narrow[key][3],single[key][0],atol=1e-8)
        np.testing.assert_allclose(batch['revisit_anchor'],c.band_scores(replace(loaded,readout='neighbor'),query)['neighbor_anchor'],atol=1e-9)
    if primary in ('contrast','align','neighbor','revisit'):
        d=values['simplex_distances']
        np.testing.assert_allclose(d,diag[0][fields.index('simplex'),3],atol=1e-6)
        challenger=classes.index(values['simplex_rival'])
        assert challenger!=winner and values['simplex_separation']>=2.
        assert values['simplex_gap']==pytest.approx(d[challenger]-d[winner])
        assert np.isfinite(d).all()
    w=values['native_weights']
    assert len(w)==7 and np.isclose(np.sum(w),1) and np.min(w)>=.5/7
    direct=c.prism.pamf(state.methods[-1].features)
    assert direct.shape==(130,7,128)
    np.testing.assert_allclose(np.linalg.norm(direct,axis=2),1.,atol=1e-6)
    assert np.all(np.isfinite(values['local_distances']))
    order=np.array([8,3,0,4,3])
    for key,value in c.band_scores(loaded,take(query,order)).items():
        np.testing.assert_allclose(value,batch[key][order],atol=1e-8)
    with pytest.raises(ValueError):
        loaded.predict_one(query)
    with pytest.raises(ValueError):
        c.periodic.Bank.load(tmp_path/f'{primary}-0.npz',state.methods[-1])
