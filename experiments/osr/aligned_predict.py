"""Aligned, no-query-fit OSR. No classifier decisions or private roles here."""
import os
import sys
from time import perf_counter
import numpy as np

from .aligned_fields import Bank, BLOCKS, WIDTH, ARMS, SPACE

R97 = '20261228-phase2-scalr-r88-pagr-dual-wisig-s2026092701-r97'


def check_config(c):
    if c["verifier"]=="aligned_balanced_gallery" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_prior_arrival" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_packet_precision" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_two_scatter" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_prequential_mix" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_angular_member" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_joint_endpoint" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_nested_tilt" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_edge_coupling" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_roster_signature" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_impostor_precision" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_projected_roster" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_set_logistic" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_orbit_radius" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_conditional_alignment" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_shared_readout" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_tangent_identity" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_spherical_identity" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_paired_revision" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_entry_cohort" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_joint_history" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_matched_selection" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_arrival_errors" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_deletion_likelihood" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_cross_view" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_support_span" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_old_space" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_initial_head" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_rank_gate" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_conditional_birth" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_birth_witness" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_protected_cohort" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_within_clock" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_association" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_prequential" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_relation" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_innovation" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_matrix_gp" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_field_gp" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_finite_field" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_pilot_ratio" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_temporal_spd" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_matched_trials" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_orbit_covariance" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_phase_integral" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_bispectrum" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_conditional_pool" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_integral" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_envelope_memory" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_coherence" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_tilt" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_carrier" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_oscillator" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 unbound references")
    if c["verifier"]=="aligned_prepared" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r181":
        raise ValueError("Expected R181 frozen baseline")
    if c["verifier"]=="aligned_transient" and c.get("score_ref")!="20261230-phase2-osr-aligned-wisig-s2026092701-r180":
        raise ValueError("Expected frozen R180 registration and unbound table")
    if c['verifier'] in ('aligned_pagr','aligned_anchors','aligned_assignment','aligned_nomination','aligned_alternative','aligned_complement','aligned_three_state','aligned_predictive_tail','aligned_renewal','aligned_coupled','aligned_projected','aligned_scale_prior','aligned_view_conditional','aligned_shot_spread','aligned_enrollment_selection','aligned_choice','aligned_excluded','aligned_disjoint','aligned_scatter','aligned_repeatability','aligned_error_selection','aligned_transient','aligned_prepared','aligned_oscillator','aligned_carrier','aligned_tilt','aligned_coherence','aligned_envelope_memory','aligned_integral','aligned_conditional_pool','aligned_bispectrum','aligned_phase_integral','aligned_orbit_covariance','aligned_matched_trials','aligned_temporal_spd','aligned_pilot_ratio','aligned_finite_field','aligned_field_gp','aligned_matrix_gp','aligned_innovation','aligned_relation','aligned_prequential','aligned_association','aligned_within_clock','aligned_protected_cohort','aligned_birth_witness','aligned_conditional_birth','aligned_rank_gate','aligned_initial_head','aligned_old_space','aligned_support_span','aligned_cross_view','aligned_deletion_likelihood','aligned_arrival_errors','aligned_matched_selection','aligned_joint_history','aligned_entry_cohort','aligned_paired_revision','aligned_spherical_identity','aligned_tangent_identity','aligned_shared_readout','aligned_conditional_alignment','aligned_orbit_radius','aligned_set_logistic','aligned_projected_roster','aligned_impostor_precision','aligned_roster_signature','aligned_edge_coupling','aligned_nested_tilt','aligned_joint_endpoint','aligned_angular_member','aligned_prequential_mix','aligned_two_scatter','aligned_packet_precision','aligned_prior_arrival','aligned_balanced_gallery','aligned_component_agreement','aligned_component_tail','aligned_component_peak','aligned_group_risk','aligned_group_transport','aligned_delayed_group'):
        from .aligned_pagr import check_pagr
        check_pagr(c)
        if c['verifier'] in ('aligned_anchors','aligned_assignment','aligned_nomination','aligned_alternative','aligned_complement','aligned_three_state','aligned_predictive_tail','aligned_renewal','aligned_coupled','aligned_projected','aligned_scale_prior','aligned_view_conditional','aligned_shot_spread','aligned_enrollment_selection','aligned_choice','aligned_excluded','aligned_disjoint','aligned_scatter','aligned_repeatability','aligned_error_selection','aligned_transient','aligned_prepared','aligned_oscillator','aligned_carrier','aligned_tilt','aligned_coherence','aligned_envelope_memory','aligned_integral','aligned_conditional_pool','aligned_bispectrum','aligned_phase_integral','aligned_orbit_covariance','aligned_matched_trials','aligned_temporal_spd','aligned_pilot_ratio','aligned_finite_field','aligned_field_gp','aligned_matrix_gp','aligned_innovation','aligned_relation','aligned_prequential','aligned_association','aligned_within_clock','aligned_protected_cohort','aligned_birth_witness','aligned_conditional_birth','aligned_rank_gate','aligned_initial_head','aligned_old_space','aligned_support_span','aligned_cross_view','aligned_deletion_likelihood','aligned_arrival_errors','aligned_matched_selection','aligned_joint_history','aligned_entry_cohort','aligned_paired_revision','aligned_spherical_identity','aligned_tangent_identity','aligned_shared_readout','aligned_conditional_alignment','aligned_orbit_radius','aligned_set_logistic','aligned_projected_roster','aligned_impostor_precision','aligned_roster_signature','aligned_edge_coupling','aligned_nested_tilt','aligned_joint_endpoint','aligned_angular_member','aligned_prequential_mix','aligned_two_scatter','aligned_packet_precision','aligned_prior_arrival','aligned_balanced_gallery','aligned_component_agreement','aligned_component_tail','aligned_component_peak','aligned_group_risk','aligned_group_transport','aligned_delayed_group') and (
                c.get('pagr_ref')!='20261229-phase2-osr-aligned-wisig-s2026092701-r160'
                or c.get('dura_ref')!='20261229-phase2-osr-aligned-wisig-s2026092701-r159'
                or c.get('dura_plane')!='20261229-phase2-osr-aligned-wisig-s2026092701-r127'):
            raise ValueError('Expected frozen paired enrollment')
    if c['verifier'] in ('aligned_ramp','aligned_forward','aligned_factorized') and c.get('ramp_ref')!='20261229-phase2-osr-aligned-wisig-s2026092701-r156':
        raise ValueError('Expected aligned R156 support')
    if c['verifier'] in ('aligned_influence','aligned_ramp','aligned_forward','aligned_factorized') and c.get('member_ref')!='20261229-phase2-osr-aligned-wisig-s2026092701-r153':
        raise ValueError('Expected aligned R153 support')
    if c['verifier'] in ('aligned_offsets','aligned_rank','aligned_membership','aligned_hard_pairs','aligned_monotone','aligned_influence','aligned_ramp','aligned_forward','aligned_factorized') and c.get('field_ref')!='20261229-phase2-osr-aligned-wisig-s2026092701-r150':
        raise ValueError('Expected aligned R150 input')
    if c['verifier']=='aligned_components' and c.get('component_ref')!='20261229-phase2-osr-aligned-wisig-s2026092701-r147':
        raise ValueError('Expected aligned R147 input')
    usable = c['verifier'] in ('aligned_pagr','aligned_anchors','aligned_assignment','aligned_nomination','aligned_alternative','aligned_complement','aligned_three_state','aligned_predictive_tail','aligned_renewal','aligned_coupled','aligned_projected','aligned_scale_prior','aligned_view_conditional','aligned_shot_spread','aligned_enrollment_selection','aligned_choice','aligned_excluded','aligned_disjoint','aligned_scatter','aligned_repeatability','aligned_error_selection','aligned_transient','aligned_prepared','aligned_oscillator','aligned_carrier','aligned_tilt','aligned_coherence','aligned_envelope_memory','aligned_integral','aligned_conditional_pool','aligned_bispectrum','aligned_phase_integral','aligned_orbit_covariance','aligned_matched_trials','aligned_temporal_spd','aligned_pilot_ratio','aligned_finite_field','aligned_field_gp','aligned_matrix_gp','aligned_innovation','aligned_relation','aligned_prequential','aligned_association','aligned_within_clock','aligned_protected_cohort','aligned_birth_witness','aligned_conditional_birth','aligned_rank_gate','aligned_initial_head','aligned_old_space','aligned_support_span','aligned_cross_view','aligned_deletion_likelihood','aligned_arrival_errors','aligned_matched_selection','aligned_joint_history','aligned_entry_cohort','aligned_paired_revision','aligned_spherical_identity','aligned_tangent_identity','aligned_shared_readout','aligned_conditional_alignment','aligned_orbit_radius','aligned_set_logistic','aligned_projected_roster','aligned_impostor_precision','aligned_roster_signature','aligned_edge_coupling','aligned_nested_tilt','aligned_joint_endpoint','aligned_angular_member','aligned_prequential_mix','aligned_two_scatter','aligned_packet_precision','aligned_prior_arrival','aligned_balanced_gallery','aligned_component_agreement','aligned_component_tail','aligned_component_peak','aligned_group_risk','aligned_group_transport','aligned_delayed_group') or (c['verifier']=='aligned_fields' and 'classifier_ref' not in c) or (
        (c['verifier'] in ('aligned_transfer','aligned_uncertainty','aligned_attraction','aligned_projective','aligned_bands','aligned_conditional','aligned_envelope','aligned_directional','aligned_cohort','aligned_bivariate','aligned_selection','aligned_readout','aligned_alternate','aligned_aggregate','aligned_difficulty','aligned_reliability','aligned_precision','aligned_tangent','aligned_axis_update','aligned_components','aligned_random_effects','aligned_angular','aligned_offsets','aligned_rank','aligned_membership','aligned_hard_pairs','aligned_monotone','aligned_influence','aligned_ramp','aligned_forward','aligned_factorized') or (c['verifier']=='aligned_sequence'
         and c.get('paired_ref')=='20261229-phase2-osr-aligned-wisig-s2026092701-r128'))
        and c.get('classifier_ref')=='20261229-phase2-osr-aligned-wisig-s2026092701-r126'
        and c.get('evidence_ref')=='20261229-phase2-osr-aligned-wisig-s2026092701-r127') or (
        c['verifier']=='device_predictive' and c.get('predictive_model')=='named_plane'
        and c.get('classifier_ref')=='20261229-phase2-osr-aligned-wisig-s2026092701-r126'
        and c.get('named_verification') and c.get('classifier')=='R88')
    if not (c['aligned_run']==R97 and c['reference_run']=='20261226-phase2-osr-continual-wisig-s2026092701-r02'
            and usable and not c.get('paired_clean')
            and c['paths']==['practical'] and c['input_path']=='S0Q0' and c['seed']==2026092701
            and c['receiver']=='1-20' and c['capsule']==R97+':RX1-20' and c['shots']==5
            and c['stages']==[6,11,16,26]
            and c['splits']==[f'osr-crop24-r97-k5-c{n}' for n in c['stages']]):
        raise ValueError('Wrong compensated OSR task')


def features(reader, engine, iq, batch):
    from experiments.pamf_phase2_practical.phase_orbit import extract, ensemble_moments
    from experiments.pamf_phase2_practical.r42_suite_worker import _restore
    from experiments.pamf_phase2_practical.fast_transfer import to_numpy
    import torch

    def side(x):
        refs=[]
        def assemble(phases):
            if len(refs)!=8:
                raise ValueError('Incomplete C8 PAMF reference')
            stack=torch.stack(refs)
            refs.clear()
            ref=torch.cat((stack.mean(0),stack.std(0,unbiased=False)),1)
            return dict(ensemble_moments(phases),reference=to_numpy(ref,np.float32))
        hook=reader.response_projection.register_forward_hook(lambda m,i,o:refs.append(o))
        try:
            f,_=extract(reader,x,'cuda:0',None,batch,aggregate=assemble,
                        phase_eighths=True,fast_transfer=True)
        finally:
            hook.remove()
        return np.column_stack([f[b] for b in BLOCKS])

    a=side(iq)
    b=side(_restore(engine,iq,'cuda:0',batch,True))
    result=np.column_stack([a,b])
    if result.shape!=(len(iq),WIDTH) or not np.isfinite(result).all():
        raise ValueError('Wrong paired PAMF descriptor')
    return result


def run(path, config):
    from experiments.pamf_phase2_practical.scalr_pilot import runtime, _freeze
    from experiments.pamf_phase2_practical.io import read, write, require
    from experiments.pamf_phase2_practical.features import load_G
    from .predict import check, take
    import torch

    c,rt,root=runtime(config)
    check_config(c)
    require(path=='osr','Independent verifier required')
    dest=root/path
    dest.mkdir()
    reader,_,_=_freeze(c,rt)
    engine=load_G(rt,'cuda:0')
    probe=np.random.default_rng(90).normal(size=(2,2,256)).astype('f')
    features(reader,engine,probe,c['batch'])
    print('ALIGNED_BOTH_SMOKE_PASS',flush=True)
    cap=root.parent/c['aligned_run']/'open_capsule'
    check(read(cap/'manifest.json'),c)
    names,ids,records,states=[],[],[],[]
    state=None
    for n,sid in zip(c['stages'],c['splits'],strict=True):
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as data:
            added,tx,iq=take(data,c,sid,len(names),n,ids)
        ids.extend(added)
        names.extend(tx)
        require(names[:6]==rt['old_classes'] and len(set(names))==n,'Bad prefix')
        start=perf_counter()
        x=features(reader,engine,iq,c['batch'])
        mid=perf_counter()
        state=Bank.register(tx,x.reshape(-1,5,WIDTH),state)
        elapsed=perf_counter()-mid
        file=dest/f'state-{n}.npz'
        state.save(file)
        state=Bank.load(file)
        states.append(state)
        costs=[]
        for _ in range(6):
            tic=perf_counter()
            z=features(reader,engine,probe[:1],1)
            state.verify(z[0],names[0],space=SPACE)
            torch.cuda.synchronize()
            costs.append(1000*(perf_counter()-tic))
        records.append(dict(classes=n,split=sid,added=len(added),support_feature_s=mid-start,
            fit_s=elapsed,state_bytes=file.stat().st_size,b1_median_ms=float(np.median(costs[1:])),
            b1_p95_ms=float(np.quantile(costs[1:],.95))))
        print('ALIGNED_FROZEN',n,records[-1],flush=True)

    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'} and f['iq'].shape==(1728,2,256),'Wrong public query')
        qids=f['ids']
        require(len(set(qids))==len(qids)==1728 and not set(qids)&set(ids),'Bad query IDs')
        tic=perf_counter()
        q=features(reader,engine,f['iq'],c['batch'])
        extract_s=perf_counter()-tic
    for state,row in zip(states,records,strict=True):
        n=row['classes']
        tic=perf_counter()
        table=state.margins(q)
        require(np.allclose(table[:1],state.margins(q[:1]),rtol=0,atol=1e-8),'Dependent queries')
        row.update(decision_s=perf_counter()-tic,query_count=len(qids))
        with (dest/f'choices-{n}.npz').open('xb') as f:
            np.savez(f,ids=qids,names=state.names,split=row['split'],space=SPACE,arms=ARMS,scores=table)
        print('ALIGNED_CHOICES',n,len(q),flush=True)
    write(dest/'complete.json',dict(module=SPACE,path=path,records=records,truth_read=False,
          query_fit=False,model_seed=c['seed'],parent=c['parent'],query_features_s=extract_s,
          gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    run(*sys.argv[1:])
