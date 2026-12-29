"""Validate all aligned predictions, bind frozen R88 names, then join scoring truth."""
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import read, write, require
from . import aligned_fields
from .aligned_predict import check_config
from .score import metrics, triage, unknown_changes, development_p0, P0_SUBSETS, weights


def scheme(c):
    if c['verifier']=='aligned_balanced_gallery':
        from . import aligned_balanced_gallery
        return aligned_balanced_gallery
    if c['verifier']=='aligned_prior_arrival':
        from . import aligned_prior_arrival
        return aligned_prior_arrival
    if c['verifier']=='aligned_packet_precision':
        from . import aligned_packet_precision
        return aligned_packet_precision
    if c['verifier']=='aligned_two_scatter':
        from . import aligned_two_scatter
        return aligned_two_scatter
    if c['verifier']=='aligned_prequential_mix':
        from . import aligned_prequential_mix
        return aligned_prequential_mix
    if c['verifier']=='aligned_angular_member':
        from . import aligned_angular_member
        return aligned_angular_member
    if c['verifier']=='aligned_delayed_group':
        from . import aligned_delayed_group
        return aligned_delayed_group
    if c['verifier']=='aligned_group_transport':
        from . import aligned_group_transport
        return aligned_group_transport
    if c['verifier']=='aligned_group_risk':
        from . import aligned_group_risk
        return aligned_group_risk
    if c['verifier']=='aligned_component_peak':
        from . import aligned_component_peak
        return aligned_component_peak
    if c['verifier']=='aligned_component_tail':
        from . import aligned_component_tail
        return aligned_component_tail
    if c['verifier']=='aligned_component_agreement':
        from . import aligned_component_agreement
        return aligned_component_agreement
    if c['verifier']=='aligned_joint_endpoint':
        from . import aligned_joint_endpoint
        return aligned_joint_endpoint
    if c['verifier']=='aligned_nested_tilt':
        from . import aligned_nested_tilt
        return aligned_nested_tilt
    if c['verifier']=='aligned_edge_coupling':
        from . import aligned_edge_coupling
        return aligned_edge_coupling
    if c['verifier']=='aligned_roster_signature':
        from . import aligned_roster_signature
        return aligned_roster_signature
    if c['verifier']=='aligned_impostor_precision':
        from . import aligned_impostor_precision
        return aligned_impostor_precision
    if c['verifier']=='aligned_projected_roster':
        from . import aligned_projected_roster
        return aligned_projected_roster
    if c['verifier']=='aligned_set_logistic':
        from . import aligned_set_logistic
        return aligned_set_logistic
    if c['verifier']=='aligned_orbit_radius':
        from . import aligned_orbit_radius
        return aligned_orbit_radius
    if c['verifier']=='aligned_conditional_alignment':
        from . import aligned_conditional_alignment
        return aligned_conditional_alignment
    if c['verifier']=='aligned_shared_readout':
        from . import aligned_shared_readout
        return aligned_shared_readout
    if c['verifier']=='aligned_tangent_identity':
        from . import aligned_tangent_identity
        return aligned_tangent_identity
    if c['verifier']=='aligned_spherical_identity':
        from . import aligned_spherical_identity
        return aligned_spherical_identity
    if c['verifier']=='aligned_paired_revision':
        from . import aligned_paired_revision
        return aligned_paired_revision
    if c['verifier']=='aligned_entry_cohort':
        from . import aligned_entry_cohort
        return aligned_entry_cohort
    if c['verifier']=='aligned_joint_history':
        from . import aligned_joint_history
        return aligned_joint_history
    if c['verifier']=='aligned_matched_selection':
        from . import aligned_matched_selection
        return aligned_matched_selection
    if c['verifier']=='aligned_arrival_errors':
        from . import aligned_arrival_errors
        return aligned_arrival_errors
    if c['verifier']=='aligned_deletion_likelihood':
        from . import aligned_deletion_likelihood
        return aligned_deletion_likelihood
    if c['verifier']=='aligned_cross_view':
        from . import aligned_cross_view
        return aligned_cross_view
    if c['verifier']=='aligned_support_span':
        from . import aligned_support_span
        return aligned_support_span
    if c['verifier']=='aligned_old_space':
        from . import aligned_old_space
        return aligned_old_space
    if c['verifier']=='aligned_initial_head':
        from . import aligned_initial_head
        return aligned_initial_head
    if c['verifier']=='aligned_rank_gate':
        from . import aligned_rank_gate
        return aligned_rank_gate
    if c['verifier']=='aligned_conditional_birth':
        from . import aligned_conditional_birth
        return aligned_conditional_birth
    if c['verifier']=='aligned_birth_witness':
        from . import aligned_birth_witness
        return aligned_birth_witness
    if c['verifier']=='aligned_protected_cohort':
        from . import aligned_protected_cohort
        return aligned_protected_cohort
    if c['verifier']=='aligned_within_clock':
        from . import aligned_within_clock
        return aligned_within_clock
    if c['verifier']=='aligned_association':
        from . import aligned_association
        return aligned_association
    if c['verifier']=='aligned_prequential':
        from . import aligned_prequential
        return aligned_prequential
    if c['verifier']=='aligned_relation':
        from . import aligned_relation
        return aligned_relation
    if c['verifier']=='aligned_innovation':
        from . import aligned_innovation
        return aligned_innovation
    if c['verifier']=='aligned_matrix_gp':
        from . import aligned_matrix_gp
        return aligned_matrix_gp
    if c['verifier']=='aligned_field_gp':
        from . import aligned_field_gp
        return aligned_field_gp
    if c['verifier']=='aligned_finite_field':
        from . import aligned_finite_field
        return aligned_finite_field
    if c['verifier']=='aligned_pilot_ratio':
        from . import aligned_pilot_ratio
        return aligned_pilot_ratio
    if c['verifier']=='aligned_temporal_spd':
        from . import aligned_temporal_spd
        return aligned_temporal_spd
    if c['verifier']=='aligned_matched_trials':
        from . import aligned_matched_trials
        return aligned_matched_trials
    if c['verifier']=='aligned_orbit_covariance':
        from . import aligned_orbit_covariance
        return aligned_orbit_covariance
    if c['verifier']=='aligned_phase_integral':
        from . import aligned_phase_integral
        return aligned_phase_integral
    if c['verifier']=='aligned_bispectrum':
        from . import aligned_bispectrum
        return aligned_bispectrum
    if c['verifier']=='aligned_conditional_pool':
        from . import aligned_conditional_pool
        return aligned_conditional_pool
    if c['verifier']=='aligned_integral':
        from . import aligned_integral
        return aligned_integral
    if c['verifier']=='aligned_envelope_memory':
        from . import aligned_envelope_memory
        return aligned_envelope_memory
    if c['verifier']=='aligned_coherence':
        from . import aligned_coherence
        return aligned_coherence
    if c['verifier']=='aligned_tilt':
        from . import aligned_tilt
        return aligned_tilt
    if c['verifier']=='aligned_carrier':
        from . import aligned_carrier
        return aligned_carrier
    if c['verifier']=='aligned_oscillator':
        from . import aligned_oscillator
        return aligned_oscillator
    if c['verifier']=='aligned_prepared':
        from . import aligned_prepared
        return aligned_prepared
    if c['verifier']=='aligned_transient':
        from . import aligned_transient
        return aligned_transient
    if c['verifier']=='aligned_error_selection':
        from . import aligned_error_selection
        return aligned_error_selection
    if c['verifier']=='aligned_repeatability':
        from . import aligned_repeatability
        return aligned_repeatability
    if c['verifier']=='aligned_scatter':
        from . import aligned_scatter
        return aligned_scatter
    if c['verifier']=='aligned_disjoint':
        from . import aligned_disjoint
        return aligned_disjoint
    if c['verifier']=='aligned_excluded':
        from . import aligned_excluded
        return aligned_excluded
    if c['verifier']=='aligned_choice':
        from . import aligned_choice
        return aligned_choice
    if c['verifier']=='aligned_enrollment_selection':
        from . import aligned_enrollment_selection
        return aligned_enrollment_selection
    if c['verifier']=='aligned_shot_spread':
        from . import aligned_shot_spread
        return aligned_shot_spread
    if c['verifier']=='aligned_view_conditional':
        from . import aligned_view_conditional
        return aligned_view_conditional
    if c['verifier']=='aligned_scale_prior':
        from . import aligned_scale_prior
        return aligned_scale_prior
    if c['verifier']=='aligned_projected':
        from . import aligned_projected
        return aligned_projected
    if c['verifier']=='aligned_coupled':
        from . import aligned_coupled
        return aligned_coupled
    if c['verifier']=='aligned_renewal':
        from . import aligned_renewal
        return aligned_renewal
    if c['verifier']=='aligned_predictive_tail':
        from . import aligned_predictive_tail
        return aligned_predictive_tail
    if c['verifier']=='aligned_three_state':
        from . import aligned_three_state
        return aligned_three_state
    if c['verifier']=='aligned_complement':
        from . import aligned_complement
        return aligned_complement
    if c['verifier']=='aligned_alternative':
        from . import aligned_alternative
        return aligned_alternative
    if c['verifier']=='aligned_nomination':
        from . import aligned_nomination
        return aligned_nomination
    if c['verifier']=='aligned_assignment':
        from . import aligned_assignment
        return aligned_assignment
    if c['verifier']=='aligned_anchors':
        from . import aligned_anchors
        return aligned_anchors
    if c['verifier']=='aligned_pagr':
        from . import aligned_pagr
        return aligned_pagr
    if c['verifier']=='aligned_factorized':
        from . import aligned_factorized
        return aligned_factorized
    if c['verifier']=='aligned_forward':
        from . import aligned_forward
        return aligned_forward
    if c['verifier']=='aligned_ramp':
        from . import aligned_ramp
        return aligned_ramp
    if c['verifier']=='aligned_influence':
        from . import aligned_influence
        return aligned_influence
    if c['verifier']=='aligned_monotone':
        from . import aligned_monotone
        return aligned_monotone
    if c['verifier']=='aligned_hard_pairs':
        from . import aligned_hard_pairs
        return aligned_hard_pairs
    if c['verifier']=='aligned_membership':
        from . import aligned_membership
        return aligned_membership
    if c['verifier']=='aligned_rank':
        from . import aligned_rank
        return aligned_rank
    if c['verifier']=='aligned_offsets':
        from . import aligned_offsets
        return aligned_offsets
    if c['verifier']=='aligned_angular':
        from . import aligned_angular
        return aligned_angular
    if c['verifier']=='aligned_random_effects':
        from . import aligned_random_effects
        return aligned_random_effects
    if c['verifier']=='aligned_components':
        from . import aligned_components
        return aligned_components
    if c['verifier']=='aligned_axis_update':
        from . import aligned_axis_update
        return aligned_axis_update
    if c['verifier']=='aligned_tangent':
        from . import aligned_tangent
        return aligned_tangent
    if c['verifier']=='aligned_precision':
        from . import aligned_precision
        return aligned_precision
    if c['verifier']=='aligned_reliability':
        from . import aligned_reliability
        return aligned_reliability
    if c['verifier']=='aligned_difficulty':
        from . import aligned_difficulty
        return aligned_difficulty
    if c['verifier']=='aligned_aggregate':
        from . import aligned_aggregate
        return aligned_aggregate
    if c['verifier']=='aligned_alternate':
        from . import aligned_alternate
        return aligned_alternate
    if c['verifier']=='aligned_readout':
        from . import aligned_readout
        return aligned_readout
    if c['verifier']=='aligned_selection':
        from . import aligned_selection
        return aligned_selection
    if c['verifier']=='aligned_bivariate':
        from . import aligned_bivariate
        return aligned_bivariate
    if c['verifier']=='aligned_cohort':
        from . import aligned_cohort
        return aligned_cohort
    if c['verifier']=='aligned_directional':
        from . import aligned_directional
        return aligned_directional
    if c['verifier']=='aligned_envelope':
        from . import aligned_envelope
        return aligned_envelope
    if c['verifier']=='aligned_conditional':
        from . import aligned_conditional
        return aligned_conditional
    if c['verifier']=='aligned_bands':
        from . import aligned_bands
        return aligned_bands
    if c['verifier']=='aligned_projective':
        from . import aligned_projective
        return aligned_projective
    if c['verifier']=='aligned_attraction':
        from . import aligned_attraction
        return aligned_attraction
    if c['verifier']=='aligned_uncertainty':
        from . import aligned_uncertainty
        return aligned_uncertainty
    if c['verifier']=='aligned_sequence':
        from . import aligned_sequence
        return aligned_sequence
    if c['verifier']=='aligned_transfer':
        from . import aligned_transfer
        return aligned_transfer
    return aligned_fields


def bind(root,c):
    check_config(c)
    ARMS,SPACE=scheme(c).ARMS,scheme(c).SPACE
    head=root.parent/c['classifier_ref'] if 'classifier_ref' in c and c['verifier'] not in ('aligned_joint_endpoint','aligned_component_agreement','aligned_component_tail','aligned_component_peak','aligned_group_risk','aligned_group_transport','aligned_delayed_group') else root
    costs={}
    for path,mod in [('practical','R88/neighbor'),('osr',SPACE)]:
        done=read((head if path=='practical' else root)/path/'complete.json')
        require(done['module']==mod and done['path']==path and not done['truth_read']
                and not done['query_fit'] and done['parent']==c['parent'] and done['model_seed']==c['seed']
                and [(r['classes'],r['split'],r['query_count']) for r in done['records']]==
                [(n,s,1728) for n,s in zip(c['stages'],c['splits'])],'Missing prediction records')
        costs[path]=done
    require(costs['practical']['input_path']=='S0Q0','Wrong candidate path')
    if c['verifier'] in ('aligned_pagr','aligned_anchors','aligned_assignment','aligned_nomination','aligned_alternative','aligned_complement','aligned_three_state','aligned_predictive_tail','aligned_renewal','aligned_coupled','aligned_projected','aligned_scale_prior','aligned_view_conditional','aligned_shot_spread','aligned_enrollment_selection','aligned_choice','aligned_excluded','aligned_disjoint','aligned_scatter','aligned_repeatability','aligned_error_selection','aligned_transient','aligned_prepared','aligned_oscillator','aligned_carrier','aligned_tilt','aligned_coherence','aligned_envelope_memory','aligned_integral','aligned_conditional_pool','aligned_bispectrum','aligned_phase_integral','aligned_orbit_covariance','aligned_matched_trials','aligned_temporal_spd','aligned_pilot_ratio','aligned_finite_field','aligned_field_gp','aligned_matrix_gp','aligned_innovation','aligned_relation','aligned_prequential','aligned_association','aligned_within_clock','aligned_protected_cohort','aligned_birth_witness','aligned_conditional_birth','aligned_rank_gate','aligned_initial_head','aligned_old_space','aligned_support_span','aligned_cross_view','aligned_deletion_likelihood','aligned_arrival_errors','aligned_matched_selection','aligned_joint_history','aligned_entry_cohort','aligned_paired_revision','aligned_spherical_identity','aligned_tangent_identity','aligned_shared_readout','aligned_conditional_alignment','aligned_orbit_radius','aligned_set_logistic','aligned_projected_roster','aligned_impostor_precision','aligned_roster_signature','aligned_edge_coupling','aligned_nested_tilt','aligned_joint_endpoint','aligned_angular_member','aligned_prequential_mix','aligned_two_scatter','aligned_packet_precision','aligned_prior_arrival','aligned_balanced_gallery','aligned_component_agreement','aligned_component_tail','aligned_component_peak','aligned_group_risk','aligned_group_transport','aligned_delayed_group'):
        require(all(costs['osr'][k]==c[k] for k in ('recovery','recovery_run','scope')),
                'Wrong PAGR diagnostic')
    ids=None
    results={}
    prefix=[]
    for n,sid in zip(c['stages'],c['splits'],strict=True):
        with np.load(head/'practical'/f'pred-{n}.npz',allow_pickle=False) as a, \
             np.load(root/'osr'/f'choices-{n}.npz',allow_pickle=False) as b:
            if ids is None:
                ids=a['ids']
            names=a['names'].tolist()
            require(len(set(ids))==len(ids)==1728 and np.array_equal(ids,a['ids'])
                    and np.array_equal(ids,b['ids']) and str(a['split'])==str(b['split'])==sid
                    and str(a['arm'])=='neighbor' and tuple(b['arms'])==ARMS and str(b['space'])==SPACE
                    and len(set(names))==len(names)==n and names==b['names'].tolist()
                    and names[:len(prefix)]==prefix,'Wrong R88/OSR pairing')
            prefix=names
            pred,table=a['y'],b['scores']
            require(pred.shape==(len(ids),) and pred.dtype.kind in 'iu' and ((pred>=0)&(pred<n)).all()
                    and table.shape==(len(ids),n,len(ARMS)) and np.isfinite(table).all(),'Invalid table')
            selected=table[np.arange(len(ids)),pred]
            results[n]=(pred,selected)
            with (root/'osr'/f'pred-{n}.npz').open('xb') as f:
                np.savez(f,ids=ids,names=names,split=sid,y=pred,score=selected,arms=ARMS)
    print('ALIGNED_BOUND',len(results),len(ids),flush=True)
    return ids,results,costs,prefix


def low_far(y,n,hit,s):
    ix=np.argsort(-s,kind='stable')
    ends=np.r_[np.diff(s[ix])!=0,True]
    far=weights(y,y>=n)[ix].cumsum()[ends]
    a=(weights(y,y<n)*hit)[ix].cumsum()[ends]
    return float(a[far<=.1+1e-12].max(initial=0))


def run(config):
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    c,_,root=runtime(config)
    ids,results,costs,names=bind(root,c)
    ARMS,PRIMARY=scheme(c).ARMS,scheme(c).PRIMARY
    truth=read(root.parent/c['reference_run']/'private/truth.json')
    idx={v['id']:v for v in truth['queries']}
    require(len(truth['queries'])==len(ids) and set(idx)==set(ids)
            and names==truth['roster'][:26],'Scorer mapping mismatch')
    y,day,scene=[np.array([idx[x][key] for x in ids]) for key in ('y','day','scene')]
    require(np.array_equal(np.bincount(y),np.full(36,48)) and set(scene)==set(P0_SUBSETS[1:]),
            'Missing device or scene')
    subsets={'all':np.ones(len(ids),bool)}
    for g in (day,scene):
        subsets.update({str(v):g==v for v in np.unique(g)})
    rows,devices,pairs,conditional=[],[],[],[]
    previous={}
    last=0
    for n,(p,s) in results.items():
        known,hit=y<n,p==y
        same=dict(path='practical',n=n)
        for j,arm in enumerate(ARMS):
            accept=s[:,j]>=0
            conditional.append(dict(**same,arm=arm,**triage(y,n,p,s[:,j])))
            for label,m in subsets.items():
                o=metrics(y[m],n,p[m],s[m,j],truth['near'][str(n)],last,previous.get((arm,label)),26)
                if label=='all':
                    o['correct_at_far10']=low_far(y,n,hit,s[:,j])
                rows.append(dict(**same,arm=arm,subset=label,**o))
                previous[arm,label]=accept[m],hit[m]
            for k,name in enumerate(truth['roster']):
                m=y==k
                role='old' if k<6 else 'history' if k<last else 'batch' if k<n else 'future' if k<26 else 'permanent'
                devices.append(dict(**same,arm=arm,tx=name,role=role,count=int(m.sum()),
                    B=float(hit[m].mean()) if k<n else None,A=float((hit&accept)[m].mean()) if k<n else None,
                    C=float(accept[m].mean()),R=float((~accept)[m].mean()) if k>=n else None))
            if arm!=PRIMARY:
                a=s[:,ARMS.index(PRIMARY)]>=0
                pairs.append(dict(**same,arm=PRIMARY,control=arm,corrected_accept=int((known&hit&a&~accept).sum()),
                    lost_accept=int((known&hit&accept&~a).sum()),prevented_wrong=int((known&~hit&~a&accept).sum()),
                    added_wrong=int((known&~hit&a&~accept).sum()),**unknown_changes(known,a,accept)))
        last=n
    out=root/'summary'
    for key,value in [('metrics',rows),('devices',devices),('triage',conditional),('pairs',pairs)]:
        write(out/(key+'.json'),value)
    passed=development_p0(rows,PRIMARY,c['paths'],c['stages'])
    write(out/'status.json',dict(complete=True,development_only=True,primary=PRIMARY,
          candidate_conditioned=True,joint_verifier=False,P0_development=passed,P0_subsets=P0_SUBSETS,
          independent_confirmation=False,queries=len(ids),predictions=len(results),costs=costs,
          capsule=c['capsule'],split_ids=c['splits'],arms=ARMS,
          classifier_ref=c['run_id'] if c['verifier'] in ('aligned_joint_endpoint','aligned_component_agreement','aligned_component_tail','aligned_component_peak','aligned_group_risk','aligned_group_transport','aligned_delayed_group') else c.get('classifier_ref',c['run_id']),
          builder=read(root.parent/c['aligned_run']/'open_capsule/manifest.json')))
    print('SCORED',len(ids),len(rows),passed,flush=True)


if __name__=='__main__':
    run(sys.argv[1])
