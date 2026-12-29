"""Separate truth-side process. No functions here are imported by the predictor."""
from pathlib import Path

import numpy as np

from experiments.pamf_phase2_practical.io import read, require, write
def methods(cfg):
    if cfg.get('verifier')=='calibration':
        from .calibration import ARMS,PRIMARY
    elif cfg.get('verifier')=='calendar':
        from .calendar import ARMS,PRIMARY
    elif cfg.get('verifier')=='twins':
        from .twins import ARMS,PRIMARY
    elif cfg.get('verifier')=='precision':
        from .precision import ARMS,PRIMARY
    elif cfg.get('verifier')=='compact_bank':
        from .compact_predict import ARMS,PRIMARY
    elif cfg.get('verifier')=='versioned_admission':
        from .versioned_admission import ARMS,PRIMARY
    elif cfg.get('verifier')=='device_predictive':
        from .device_predictive import resolve
        model=resolve(cfg)
        ARMS,PRIMARY=model.ARMS,model.PRIMARY
    elif cfg.get('verifier')=='pair_interaction':
        from .pair_interaction import ARMS,PRIMARY
    elif cfg.get('verifier')=='support_influence':
        from .support_influence import ARMS,PRIMARY
    elif cfg.get('verifier')=='cohort_offset':
        from .cohort_offset import ARMS,PRIMARY
    elif cfg.get('verifier')=='cohort_preference':
        from .cohort_preference import ARMS,PRIMARY
    elif cfg.get('verifier')=='cohort_agreement':
        from .cohort_agreement import ARMS,PRIMARY
    elif cfg.get('verifier')=='transfer_strength':
        from .transfer_strength import ARMS,PRIMARY
    elif cfg.get('verifier')=='crossed_strength':
        from .crossed_strength import ARMS,PRIMARY
    elif cfg.get('verifier')=='identity_mixture':
        from .identity_mixture import ARMS,PRIMARY
    elif cfg.get('verifier')=='gallery_projection':
        from .gallery_projection import ARMS,PRIMARY
    elif cfg.get('verifier')=='witness_persistence':
        from .witness_persistence import ARMS,PRIMARY
    elif cfg.get('verifier')=='branch_correlation':
        from .branch_correlation import ARMS,PRIMARY
    elif cfg.get('verifier')=='conditional_recovery':
        from .conditional_recovery import ARMS,PRIMARY
    elif cfg.get('verifier')=='reciprocal_review':
        from .reciprocal_review import ARMS,PRIMARY
    elif cfg.get('verifier')=='local_exposure':
        from .local_exposure import ARMS,PRIMARY
    elif cfg.get('verifier')=='template_exposure':
        from .template_exposure import ARMS,PRIMARY
    elif cfg.get('verifier')=='orbit_kernel':
        from .orbit_kernel import ARMS,PRIMARY
    elif cfg.get('verifier')=='family_agreement':
        from .family_agreement import ARMS,PRIMARY
    elif cfg.get('verifier')=='identity_guard':
        from .identity_guard import ARMS,PRIMARY
    elif cfg.get('verifier')=='day_subspace':
        from .day_subspace import ARMS,PRIMARY
    elif cfg.get('verifier')=='registration_wccn':
        from .registration_wccn import ARMS,PRIMARY
    elif cfg.get('verifier')=='axis_transfer':
        from .axis_transfer import ARMS,PRIMARY
    elif cfg.get('verifier')=='cycle_pair':
        from .cycle_pair import ARMS,PRIMARY
    elif cfg.get('verifier')=='mirror':
        from .mirror import ARMS,PRIMARY
    elif cfg.get('verifier')=='replicates':
        from .replicates import ARMS,PRIMARY
    elif cfg.get('verifier')=='slope':
        from .slope import ARMS,PRIMARY
    elif cfg.get('verifier')=='signature':
        from .signature import ARMS,PRIMARY
    elif cfg.get('verifier')=='conditional':
        from .conditional import ARMS,PRIMARY
    elif cfg.get('verifier')=='competition':
        from .competition import ARMS,PRIMARY
    elif cfg.get('verifier')=='support_transfer':
        from .support_transfer import ARMS,PRIMARY
    elif cfg.get('verifier')=='crossfield':
        from .crossfield import ARMS,PRIMARY
    elif cfg.get('verifier')=='ranking':
        from .ranking import ARMS,PRIMARY
    elif cfg.get('verifier')=='profile':
        from .profile import ARMS,PRIMARY
    elif cfg.get('verifier')=='relative':
        from .relative import ARMS,PRIMARY
    elif cfg.get('verifier')=='tangent':
        from .tangent import ARMS,PRIMARY
    elif cfg.get('verifier')=='window':
        from .window import ARMS,PRIMARY
    elif cfg.get('verifier')=='handover':
        from .handover import ARMS,PRIMARY
    elif cfg.get('verifier')=='revocation':
        from .revocation import ARMS,PRIMARY
    elif cfg.get('verifier')=='endpoint':
        from .endpoint import ARMS,PRIMARY
    elif cfg.get('verifier')=='removal':
        from .removal import ARMS,PRIMARY
    elif cfg.get('verifier')=='order':
        from .order import ARMS,PRIMARY
    elif cfg.get('verifier')=='admission':
        from .admission import ARMS,PRIMARY
    elif cfg.get('verifier')=='spectral':
        from .spectral import ARMS,PRIMARY
    elif cfg.get('verifier')=='standalone':
        from .portable import ARMS,PRIMARY
    elif cfg.get('verifier')=='cohort':
        from .cohort import ARMS,PRIMARY
    elif cfg.get('verifier')=='transition':
        from .transition import ARMS,PRIMARY
    elif cfg.get('verifier')=='shared_negative':
        from .shared_negative import ARMS,PRIMARY
    elif cfg.get('verifier')=='quality':
        from .quality import ARMS,PRIMARY
    elif cfg.get('verifier')=='fusion':
        from .fusion import ARMS,PRIMARY
    elif cfg.get('verifier')=='rival':
        from .rival import ARMS,PRIMARY
    elif cfg.get('verifier')=='response':
        from .response import ARMS,PRIMARY
    elif cfg.get('verifier')=='tails':
        from .tails import ARMS,PRIMARY
    elif cfg.get('verifier')=='drift':
        from .drift import ARMS,PRIMARY
    elif cfg.get('verifier')=='preamble':
        from .preamble import ARMS,PRIMARY
    elif cfg.get('verifier')=='paired':
        from .paired import ARMS,PRIMARY
    elif cfg.get('verifier')=='contrast':
        from .contrast_space import ARMS,PRIMARY
    elif cfg.get('verifier')=='exposure':
        from .exposure import ARMS,PRIMARY
    elif cfg.get('verifier')=='r20':
        from .r20_gate import ARMS,PRIMARY
    elif cfg.get('verifier')=='representation':
        from .channel_repr import ARMS,PRIMARY
    elif cfg.get('verifier')=='transfer':
        from .transfer import ARMS,PRIMARY
    elif cfg.get('verifier')=='expansion':
        from .expansion import ARMS,PRIMARY
    elif cfg.get('verifier')=='gallery':
        from .gallery import ARMS,PRIMARY
    else:
        from .verifier import ARMS,PRIMARY
    return ARMS,PRIMARY



def weights(y,mask):
    labels,inv,count = np.unique(y[mask],return_inverse=True,return_counts=True)
    w = np.zeros(len(y))
    if len(labels):
        w[mask] = 1/(len(labels)*count[inv])
    return w


def macro(y,mask,event):
    return float(weights(y,mask)@event) if mask.any() else None


def ranking(score,k,u,correct):
    # Descending, group ties BEFORE integrating. Equal class weight on each side.
    if not k.any() or not u.any():
        return dict(auc=None,oscr=None,upper_R=None)
    order = np.argsort(-score,kind='stable')
    ends = np.r_[np.diff(score[order])!=0,True]
    def curve(a):
        return np.r_[0.,np.cumsum(a[order])[ends]]
    x,c,a = curve(u),curve(k),curve(k*correct)
    def area(t):
        return float(np.clip(np.diff(x)@((t[1:]+t[:-1])/2),0,1))
    # Descriptive envelope only. Do not export or select a threshold.
    ok = (c>=.90-1e-12)&(a>=k@correct-.02-1e-12)
    return dict(auc=area(c),oscr=area(a),upper_R=float(np.clip(1-x[ok].min(),0,1)))


def metrics(y,n,pred,score,near,last,prev,end):
    known = y<n
    unk = ~known
    k,u = weights(y,known),weights(y,unk)
    hit,accept = pred==y,score>=0
    role = {'old':y<6,'history':(y>=6)&(y<last),'batch':(y>=last)&known if last else y<0,
            'future':unk&(y<end),'permanent':y>=end,'near':np.isin(y,near)&unk}
    B,C,A = [float(k@e) if known.any() else None for e in (hit,accept,hit&accept)]
    R = macro(y,unk,~accept)
    W = macro(y,known,accept&~hit)
    out = dict(B=B,C=C,A=A,W=W,R=R,loss=None if B is None else B-A,
               FR=macro(y,known,~accept),FAR=macro(y,unk,accept),known=int(known.sum()),unknown=int(unk.sum()),
               H=None if A is None or R is None else (2*A*R/(A+R) if A+R else 0.),
               **ranking(score,k,u,hit))
    for name,mask in role.items():
        out[name] = dict(count=int(mask.sum()),devices=len(np.unique(y[mask])),
            accept=macro(y,mask,accept),correct=macro(y,mask,accept&hit) if name in ('old','history','batch') else None,
            reject=macro(y,mask,~accept))
    if prev is not None:
        prior,prior_hit = prev
        moved = role['batch']
        fixed = role['permanent']
        out.update(before=macro(y,moved,~prior),joint=macro(y,moved,~prior&accept&hit),
            near_to_batch=macro(y,role['near'],accept&(pred>=last)),
            fixed_delta=macro(y,fixed,accept.astype(float)-prior),
            fixed_added=int((fixed&accept&~prior).sum()),fixed_removed=int((fixed&~accept&prior).sum()),
            retained=int(((y<last)&prior&prior_hit&accept&hit).sum()),
            lost=int(((y<last)&prior&prior_hit&~(accept&hit)).sum()))
    return out


def triage(y,n,p,score):
    """Condition the original TX-macro distribution without rebalancing after selection."""
    known = y<n
    k,u = weights(y,known),weights(y,~known)
    hit = p==y
    b = float(k@hit)
    out = dict(B=b)
    for name,m,allowance in [('hit',hit,.02),('miss',~hit,.10)]:
        w = k*m
        mass = w.sum()
        if mass>0 and u.any():
            conditional = w/mass
            needed = max(0.,1-allowance/mass)
            out[name+'_auc'] = ranking(score,conditional,u,hit)['auc']
            out[name+'_necessary_auc'] = .90*needed
            out[name+'_accept'] = float(conditional@(score>=0))
        else:
            for key in ('auc','necessary_auc','accept'):
                out[name+'_'+key] = None
    return out


def unknown_changes(known,current,reference):
    unknown = ~known
    prevented = int((unknown & reference & ~current).sum())
    added = int((unknown & current & ~reference).sum())
    require(added-prevented==int(current[unknown].sum())-int(reference[unknown].sum()),
            'Paired changes must match the net change in false accepts')
    return dict(prevented_unknown=prevented,added_unknown=added)


def response_pairs(file,ids,path,n,y,p,arms):
    with np.load(file,allow_pickle=False) as f:
        ev = f['evidence']
        require(np.array_equal(f['ids'],ids) and ev.shape==(len(y),6*n)
                and np.isfinite(ev).all(),'Invalid frequency diagnostics')
    e = ev.reshape(len(y),6,n)
    gap = e[:,0].copy()
    known = y<n
    idx = np.flatnonzero(known)
    # Selection uses only CFO distance. Include a tie at half weight in the paired AUC.
    gap[idx,y[idx]] = np.inf
    wrong = gap.argmin(1)
    out = []
    for j,name in enumerate(arms[:5]):
        h = e[:,j+1]
        diff = h[idx,y[idx]]-h[idx,wrong[idx]]
        wins = np.zeros(len(y))
        wins[idx] = (diff>0)+.5*(diff==0)
        for label,mask in [('known',known),('correct',p==y),('mistaken',known&(p!=y)),
                           ('old',y<6),('enrolled',known&(y>=6))]:
            out.append(dict(path=path,n=n,arm=name,role=label,count=int(mask.sum()),
                            frequency_rival_win=macro(y,mask,wins),
                            top_identity=macro(y,mask,h.argmax(1)==y)))
    return out


def collisions(file,ids,path,n,y,p,s,near,end,arms):
    with np.load(file,allow_pickle=False) as f:
        require(np.array_equal(f['ids'],ids) and f['evidence'].shape==(len(ids),3*n)
                and np.isfinite(f['evidence']).all(),'Invalid drift diagnostics')
        z,prob,_ = np.split(f['evidence'],3,axis=1)
    count = (abs(z)<=2).sum(1)
    weight = 1/(prob**2).sum(1)
    known = y<n
    groups = dict(known=known,correct=p==y,wrong=known&(p!=y),unknown=~known,
                  permanent=y>=end,future=(~known)&(y<end),near=(~known)&np.isin(y,near))
    result = []
    for label,g in groups.items():
        if not g.any():
            continue
        denominator = weights(y,g)
        for name,m in [('all',g),('zero',count==0),('one',count==1),('multiple',count>=2)]:
            mass = denominator@m
            if not mass:
                continue
            w = denominator*m/mass
            row = dict(path=path,n=n,role=label,neighbors=name,count=int((m&g).sum()),
                       mass=float(mass),effective=float(w@weight),mean_neighbors=float(w@count),
                       true_near=float(w[known]@(abs(z[known,y[known]])<=2)) if np.all(known[g]) else None)
            for j,arm in enumerate(arms):
                row[arm+'_accept'] = float(w@(s[:,j]>=0))
            result.append(row)
    return result


def opening_rows(root,path,n,last,ids,y,p,s,results,arms,roster,end,cohort=False,separate=False,entry=False,reordered=False):
    prev_pred,prev = results[path,last]
    evidence_dir = root/('osr' if separate else path)
    groups = 2 if entry else 4 if cohort else 1
    with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
        require(np.array_equal(file['ids'],ids) and file['evidence'].shape==(len(y),groups*n),'Broken opening IDs')
        evidence = file['evidence'].reshape(len(y),groups,n)
    with np.load(evidence_dir/f'pred-{last}.npz',allow_pickle=False) as file:
        require(np.array_equal(file['ids'],ids) and np.allclose(evidence[:,0,:last],file['evidence'][:,:last],
                rtol=1e-6,atol=1e-6),'Earlier unadjusted candidate evidence changed')
    rows,entries = [],[]
    if 'joint_transfer' in arms:
        from .transfer_strength import increments
        with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
            witness=file['witness']
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            expected=s[:,3:4]+increments(evidence[:,1],witness,state[f'coef_{n}'])
            require(np.allclose(expected,s[:,4:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,4:]>=0),'Inconsistent joint increment')
    elif any(a in arms for a in ('dual_span','conditional_gain','role_mixture','partial_linked','field_full','temporal_both','angular_joint','double_center','patch_linked','anchor_linked','align_joint','named_linear','proxy_pair','balanced_cost','joint_pair','linear_link')):
        from .cohort_offset import increments
        from .band_span import adjust
        with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
            pa,z=file['witness'][:,1],file['predictive']
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            ref=s[:,3]+increments(evidence[:,1],pa,state[f'mix_{n}'],state[f'offset_{n}'])[:,2]
            if 'pamf_paired' in arms:
                from .named_spread import recompute as spread_claim,rules
                expected=spread_claim(ref,z,rules(state,n),p)
            elif 'pamf_open' in arms:
                from .named_ground import recompute as ground_claim,rules
                expected=ground_claim(ref,z,rules(state,n),p)
            elif 'phase_slope' in arms:
                from .named_sensitivity import recompute as sensitivity_claim,rules
                expected=sensitivity_claim(ref,z,rules(state,n),p)
            elif 'rank_vote' in arms:
                from .named_vote import recompute as vote_claim,rules
                expected=vote_claim(ref,z,rules(state,n),p)
            elif 'pair_spread' in arms:
                from .named_projected import recompute as projected_claim,rules
                expected=projected_claim(ref,z,rules(state,n),p)
            elif 'plane_margin' in arms:
                from .named_plane import recompute as plane_claim,rules
                expected=plane_claim(ref,z,rules(state,n),p)
            elif 'local_radius' in arms:
                from .named_radius import recompute as radius_claim,rules
                expected=radius_claim(ref,z,rules(state,n),p)
            elif 'taper_signed' in arms:
                from .named_taper import recompute as taper_claim,rules
                expected=taper_claim(ref,z,rules(state,n),p)
            elif 'edge_match' in arms:
                from .named_boundary import recompute as boundary_claim,rules
                expected=boundary_claim(ref,z,rules(state,n),p)
            elif 'quality_residual' in arms:
                from .named_nuisance import recompute as nuisance_claim,rules
                expected=nuisance_claim(ref,z,rules(state,n),p)
            elif 'noise_mixture' in arms:
                from .named_contamination import recompute as mixture_claim,rules
                expected=mixture_claim(ref,z,rules(state,n),p)
            elif 'quality_roles' in arms:
                from .named_quality import recompute as quality_claim,rules
                expected=quality_claim(ref,z,rules(state,n),p)
            elif 'repeat_pair' in arms:
                from .named_repeat import recompute as repeat_claim,rules
                expected=repeat_claim(ref,z,rules(state,n),p)
            elif 'group_gain' in arms:
                from .named_shuffle import recompute as grouping_claim,rules
                expected=grouping_claim(ref,z,rules(state,n),p)
            elif 'library_fit' in arms:
                from .named_library import recompute as library_claim,rules
                expected=library_claim(ref,z,rules(state,n),p)
            elif 'same_packet' in arms:
                from .named_neighbor import recompute as neighbor_claim,rules
                expected=neighbor_claim(ref,z,rules(state,n),p)
            elif 'both_veto' in arms:
                from .named_veto import recompute as veto_claim,rules
                expected=veto_claim(ref,z,rules(state,n),p)
            elif 'history_min' in arms:
                from .named_history import recompute as history_claim,rules
                expected=history_claim(ref,z,rules(state,n),p)
            elif 'class_smooth' in arms:
                from .named_smooth import recompute as smooth_claim,rules
                expected=smooth_claim(ref,z,rules(state,n),p)
            elif 'hull_joint' in arms:
                from .named_hull import recompute as hull_claim,rules
                expected=hull_claim(ref,z,rules(state,n),p)
            elif 'dc_split' in arms:
                from .named_dc_split import recompute as split_claim,rules
                expected=split_claim(ref,z,rules(state,n),p)
            elif 'dc_closure' in arms:
                from .named_dc import recompute as dc_claim,rules
                expected=dc_claim(ref,z,rules(state,n),p)
            elif 'cross_moment' in arms:
                from .named_moments import recompute as moment_claim,rules
                expected=moment_claim(ref,z,rules(state,n),p)
            elif 'nested_split' in arms:
                from .named_nested import recompute as nested_claim,rules
                expected=nested_claim(ref,z,rules(state,n),p)
            elif 'prior_pool' in arms:
                from .named_pool import recompute as pool_claim,rules
                expected=pool_claim(ref,z,rules(state,n),p)
            elif 'direct_change' in arms:
                from .named_direct import recompute as direct_claim,rules
                expected=direct_claim(ref,z,rules(state,n),p)
            elif 'linear_link' in arms:
                from .named_link import recompute as link_claim,rules
                expected=link_claim(ref,z,rules(state,n),p)
            elif 'age_prior' in arms:
                from .named_age import recompute as age_claim,rules
                expected=age_claim(ref,z,rules(state,n),p)
            elif 'conditional_change' in arms:
                from .named_change import recompute as change_claim,rules
                expected=change_claim(ref,z,rules(state,n),p)
            elif 'joint_pair' in arms:
                from .named_views import recompute as views_claim,rules
                expected=views_claim(ref,z,rules(state,n),p)
            elif 'scatter_pair' in arms:
                from .named_scatter import recompute as scatter_claim,rules
                expected=scatter_claim(ref,z,rules(state,n),p)
            elif 'residual_pair' in arms:
                from .named_overlap import recompute as overlap_claim,rules
                expected=overlap_claim(ref,z,rules(state,n),p)
            elif 'balanced_cost' in arms:
                from .named_cost import recompute as cost_claim,rules
                expected=cost_claim(ref,z,rules(state,n),p)
            elif 'known_mixture' in arms:
                from .named_mixture import recompute as mix_claim,rules
                expected=mix_claim(ref,z,rules(state,n),p)
            elif 'proxy_pair' in arms:
                from .named_proxy import recompute as proxy_claim,rules
                expected=proxy_claim(ref,z,rules(state,n),p)
            elif 'named_linear' in arms:
                from .named_tail import recompute as tail_claim
                expected=tail_claim(ref,z,state[f'partial_{n}'],p)
            elif 'align_joint' in arms:
                from .support_alignment import adjust as align_response
                expected=align_response(ref,z,state[f'partial_{n}'],state[f'align_{n}'])
            elif 'patch_linked' in arms or 'anchor_linked' in arms:
                from .local_activation import adjust as patch
                expected=patch(ref,z,state[f'partial_{n}'])
            elif 'angular_signature' in arms:
                from .angular_signature import adjust as signature
                expected=signature(ref,z,state[f'sig_cal_{n}'],state[f'sig_model_{n}'])
            elif 'double_center' in arms:
                from .angular_offset import adjust as center
                expected=center(ref,z,state[f'cal_angle_{n}'],state[f'angle_bias_{n}'])
            elif 'angular_joint' in arms:
                from .angular_depth import adjust as depth
                expected=depth(ref,z,state[f'depth_{n}'])
            elif 'field_full' in arms or 'temporal_both' in arms:
                if 'profile_gap' in arms:
                    from .profile_gap import adjust as field
                else:
                    from .field_projector import adjust as field
                expected=field(ref,evidence[:,1],z,state[f'field_{n}'])
            elif 'partial_linked' in arms:
                if 'named_plus' in arms:
                    from .named_support import recompute
                    expected=recompute(ref,z,state[f'partial_{n}'],p)
                elif 'six_linked' in arms:
                    from .six_response import adjust as six
                    expected=six(ref,z,state[f'partial_{n}'])
                elif 'claim_mean' in arms:
                    from .candidate_strength import adjust as claim
                    expected=claim(ref,evidence[:,1],z,state[f'partial_{n}'])
                elif 'template_pairs' in arms:
                    from .template_density import adjust as density
                    expected=density(ref,z,state[f'partial_{n}'],state[f'density_{n}'])
                else:
                    from .partial_identity import adjust as partial
                    expected=partial(ref,z,state[f'partial_{n}'])
            elif 'role_mixture' in arms:
                from .role_mixture import adjust as roles
                expected=roles(ref,evidence[:,1],z,state[f'gain_{n}'],last,state[f'roles_{n}'])
            elif 'conditional_gain' in arms:
                if 'signed_gain' in arms:
                    from .growth_sign import adjust as growth
                else:
                    from .band_growth import adjust as growth
                expected=growth(ref,evidence[:,1],z,state[f'gain_{n}'],last)
            else:
                expected=adjust(ref,z,state[f'band_{n}'])
            require(np.allclose(expected,s[:,4:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,4:]>=0),'Inconsistent band-span margin')
    elif 'predictive_held' in arms or 'local_joint' in arms:
        if 'local_joint' in arms:
            from .moderated import increments as adjust_predictive
        else:
            from .device_predictive import increments as adjust_predictive
        from .cohort_agreement import increments
        with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
            pa=file['witness'][:,1]
            z=file['predictive']
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            tail=s[:,3:4]+increments(evidence[:,1],pa,state[f'mix_{n}'])[:,3:4]
            corrected=tail+adjust_predictive(z,state[f'cal_{n}'])
            expected=corrected if 'local_joint' in arms else np.column_stack((tail,corrected))
            require(np.allclose(expected,s[:,4:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,4:]>=0),'Inconsistent predictive margin')
    elif 'pair_only' in arms:
        from .pair_interaction import evidence as pairing
        from .cohort_agreement import increments
        with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
            pa=file['witness'][:,1]
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            tail=s[:,3:4]+increments(evidence[:,1],pa,state[f'mix_{n}'])[:,3:4]
            expected=np.column_stack((tail,tail+pairing(evidence[:,1],state[f'pair_{n}'])))
            require(np.allclose(expected,s[:,4:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,4:]>=0),'Inconsistent pair correction')
    elif 'relative_jack' in arms:
        from .support_influence import adjustments
        from .cohort_agreement import increments
        with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
            pa=file['witness'][:,1]
            effect=file['support_effects']
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            tail=s[:,3:4]+increments(evidence[:,1],pa,state[f'mix_{n}'])[:,3:4]
            expected=np.column_stack((tail,tail+adjustments(evidence[:,1],effect)))
            require(np.allclose(expected,s[:,4:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,4:]>=0),'Inconsistent support influence')
    elif 'support_offset' in arms:
        from .cohort_offset import increments
        with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
            pa=file['witness'][:,1]
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            expected=s[:,3:4]+increments(evidence[:,1],pa,state[f'mix_{n}'],state[f'offset_{n}'])
            require(np.allclose(expected,s[:,4:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,4:]>=0),'Inconsistent enrollment offset')
    elif 'preference_tail' in arms:
        from .cohort_preference import increments
        with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
            pa=file['witness'][:,1]
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            expected=s[:,3:4]+increments(evidence[:,1],pa,state[f'mix_{n}'],state[f'preference_{n}'])
            require(np.allclose(expected,s[:,4:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,4:]>=0),'Inconsistent template preferences')
    elif 'tail_match' in arms or 'residual_mix' in arms or 'cond_raw_mix' in arms:
        if 'tail_match' in arms:
            from .cohort_agreement import increments
        elif 'cond_raw_mix' in arms:
            from .crossed_strength import increments
        else:
            from .identity_mixture import increments
        with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
            pa=file['witness'][:,1]
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            expected=s[:,3:4]+increments(evidence[:,1],pa,state[f'mix_{n}'])
            require(np.allclose(expected,s[:,4:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,4:]>=0),'Inconsistent identity marginal')
    elif 'cone_set' in arms:
        from .gallery_projection import adjust
        with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
            witness=file['witness']
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            expected=adjust(s[:,3],witness,state[f'gram_{n}'],state[f'rule_{n}'])
            require(np.allclose(expected,s[:,4:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,4:]>=0),'Inconsistent set evidence')
    elif 'pa_chain' in arms:
        from .witness_persistence import screen,branch
        with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
            gaps=branch.margins(evidence[:,1],file['witness'])[:,[2,1]]
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            expected=screen(s[:,3],gaps,state[f'screen_{n}'][0],prev[:,3:])
            require(np.allclose(expected,s[:,3:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,3:]>=0),'Inconsistent persistence')
    elif 'bilinear_event' in arms:
        from .branch_correlation import step
        with np.load(evidence_dir/f'pred-{n}.npz',allow_pickle=False) as file:
            witness=file['witness']
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            require(state['counts'][-2:].tolist()==[last,n] and np.array_equal(evidence[:,1],evidence[:,2])
                    and np.array_equal(evidence[:,1],evidence[:,3]),'Invalid branch evidence')
            expected=step(evidence[:,1],prev[:,3:],last,state['cuts'][-1,3],state[f'ref_{n}'],
                          state[f'shift_{n}'][1],state[f'limits_{n}'],state[f'wait_{n}'],witness)
            require(np.allclose(expected,s[:,3:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,3:]>=0),'Inconsistent correlation witness')
    elif 'renew_event' in arms:
        if 'conditional_event' in arms:
            from .conditional_recovery import step
        else:
            from .reciprocal_review import step
        with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
            require(state['counts'][-2:].tolist()==[last,n] and np.array_equal(evidence[:,1],evidence[:,2])
                    and np.array_equal(evidence[:,1],evidence[:,3]),'Invalid review evidence')
            extra=[state[f'wait_{n}']] if 'conditional_event' in arms else []
            expected=step(evidence[:,1],prev[:,2:],last,state['cuts'][-1,3],state[f'ref_{n}'],
                          state[f'shift_{n}'][1],state[f'limits_{n}'],*extra)
            require(np.allclose(expected,s[:,2:],rtol=1e-9,atol=1e-9)
                    and np.array_equal(expected>=0,s[:,2:]>=0),'Inconsistent two-sided decision')
    for j,name in enumerate(arms):
        h = evidence[:,int(j>=2) if entry else j//2 if cohort else 0]
        winner = h.argmax(1)
        accepted,prior = s[:,j]>=0,prev[:,j]>=0
        opened = accepted&~prior
        base = 2*int(j>=2) if entry else j-1 if cohort else 0
        if ('cone_set' in arms or 'residual_mix' in arms or 'cond_raw_mix' in arms or 'joint_transfer' in arms or 'tail_match' in arms or 'local_joint' in arms or 'dual_span' in arms or 'conditional_gain' in arms or 'role_mixture' in arms or 'partial_linked' in arms or 'field_full' in arms or 'temporal_both' in arms or 'angular_joint' in arms or 'double_center' in arms or 'patch_linked' in arms or 'anchor_linked' in arms or 'align_joint' in arms or 'named_linear' in arms or 'proxy_pair' in arms or 'balanced_cost' in arms or 'joint_pair' in arms or 'linear_link' in arms) and j>=3:
            # The set likelihood can change either sign without a new winning template.
            require(np.isfinite(s[:,j]).all(),'Invalid set adjustment')
        elif 'pa_chain' in arms and j>=3:
            require(not (accepted&(s[:,3]<0)).any(),'Screen outside prior PA acceptance')
        elif 'bilinear_event' in arms and j>=3:
            require(not (accepted&(s[:,2]<0)).any(),'Witness outside global boundary')
        elif name in ('recover_event','review_event','renew_event','conditional_event') and 'renew_event' in arms:
            require(not (accepted&(s[:,2]<0)).any(),'Review outside global boundary')
        elif name in ('rolling_event','protected_event'):
            # A refit can reopen an old template even before the new winners are admitted.
            from .admission import history
            with np.load(evidence_dir/f'state-{n}.npz',allow_pickle=False) as state:
                counts = state['counts'].tolist()
                cuts = state['cuts'][:,j//2]
            require(counts[-2:]==[last,n],'Wrong rolling registration prefix')
            replay = history(h,h,counts,cuts)[:,1]
            rebased = history(h,h,counts[:-1],cuts[:-1])[:,1]>=0
            require(np.allclose(replay,s[:,j],rtol=1e-9,atol=1e-9) and
                    np.array_equal(replay>=0,accepted),'Rolling boundary replay mismatch')
            require(not (accepted&(s[:,base]<0)).any() and
                    not (accepted&~rebased&(h[:,last:].max(1)<h[:,:last].max(1))).any(),
                    'Rolling admission without winning evidence')
        elif name in ('witness_event','dual_event') and 'rolling_event' in arms:
            require(not (accepted&(s[:,5]<0)).any() and
                    not (opened&(h[:,last:].max(1)<h[:,:last].max(1))).any(),
                    'Versioned opening without winning evidence')
            if name=='dual_event':
                z=evidence[:,1]
                require(not (opened&(z[:,last:].max(1)<z[:,:last].max(1))).any(),
                        'Missing current batch confirmation')
        elif reordered and j in (4,5,6):
            # Rebuild-from-scratch controls can reopen an old winner after changing the order.
            require(not (accepted&(s[:,2]<0)).any(),'Reordered acceptance outside current global gate')
        elif (j not in (0,2) if entry else j%2 if cohort else j):
            require(not (opened&((h[:,last:].max(1)<h[:,:last].max(1))|(s[:,base]<0))).any(),
                    'Opening without winning evidence')
        for c,tx in enumerate(roster):
            role = 'existing' if c<last else 'batch' if c<n else 'future' if c<end else 'permanent'
            m = y==c
            count = lambda a:int((m&a).sum())
            rows.append(dict(path=path,n=n,arm=name,tx=tx,role=role,count=int(m.sum()),
                             before=count(prior),after=count(accepted),kept=count(accepted&prior),
                             opened=count(opened),closed=count(~accepted&prior),
                             opened_to_batch=count(opened&(p>=last)),opened_correct=count(opened&(p==y)),
                             lost_correct=count(prior&(prev_pred==y)&~(accepted&(p==y)))))
            if name in ('rolling_event','protected_event'):
                rows[-1].update(opened_via_refit=count(opened&rebased),
                                opened_via_admission=count(opened&~rebased),
                                opened_old_winner=count(opened&(winner<last)),
                                closed_after_refit=count(prior&~rebased&~accepted),
                                closed_at_final_cut=count(prior&rebased&~accepted))
        fixed = y>=end
        for c in range(last,n):
            claimed = (p==c)&opened
            entries.append(dict(path=path,n=n,arm=name,new_device=roster[c],
                 correct=int((claimed&(y==c)).sum()),fixed_claimed=int((claimed&fixed).sum()),
                 future_claimed=int((claimed&(y>=n)&~fixed).sum()),
                 fixed_winner=int((opened&fixed&(winner==c)).sum())))
    return rows,entries


def verify_predictions(root,cfg):
    if cfg.get('verifier') in ('standalone','spectral','admission','order','removal','endpoint','revocation','handover','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive','precision','twins','calendar','calibration'):
        from .join_outputs import verify_outputs
        return verify_outputs(root,cfg)
    ARMS,_ = methods(cfg)
    ids = None
    result = {}
    for path in cfg['paths']:
        done = read(root/path/'complete.json')
        require(done['path']==path and done['model_seed']==cfg['seed'] and not done['truth_read']
                and not done['query_fit'] and [r['split'] for r in done['records']]==cfg['splits'],
                'Incomplete prediction row')
        for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
            with np.load(root/path/f'pred-{n}.npz',allow_pickle=False) as f:
                p,s,q = f['y'],f['score'],f['ids']
                if ids is None:
                    ids = q
                require(str(f['split'])==sid and tuple(f['arms'])==ARMS and len(q)==len(set(q))
                        and np.array_equal(ids,q) and p.shape==(len(q),) and ((0<=p)&(p<n)).all()
                        and f['logits'].shape==(len(q),n) and np.isfinite(f['logits']).all()
                        and np.all(f['logits'][np.arange(len(q)),p]==f['logits'].max(1))
                        and s.shape==(len(q),len(ARMS)) and np.isfinite(s).all(),'Prediction mismatch')
                result[path,n] = (p,s)
    if cfg.get('verifier') in ('fusion','quality','shared_negative','transition','cohort'):
        for n in cfg['stages']:
            require(np.array_equal(result['raw',n][1],result['dura',n][1]),'Shared gate changed with candidate')
    return ids,result


P0_SUBSETS = ('all', 'practical_high', 'practical_mid', 'practical_low_suburban',
              'practical_high_urban', 'practical_mid_urban', 'practical_low_urban')


def development_p0(rows, arm, paths, stages):
    expected = {(p, n, s) for p in paths for n in stages for s in P0_SUBSETS}
    selected = [r for r in rows if r['arm'] == arm and r['subset'] in P0_SUBSETS
                and r['path'] in paths and r['n'] in stages]
    if not expected or len(selected) != len(expected):
        return False
    if {(r['path'], r['n'], r['subset']) for r in selected} != expected:
        return False
    return all(r['C'] is not None and r['C'] >= .90-1e-12
               and r['R'] is not None and r['R'] >= .90-1e-12
               and r['loss'] is not None and r['loss'] <= .02+1e-12 for r in selected)


def score(root,cfg):
    if cfg.get('verifier')=='compact_bank':
        from .compact_predict import append_controls
        append_controls(root,cfg)
    ids,results = verify_predictions(root,cfg)
    ARMS,PRIMARY = methods(cfg)
    data = root.parent/cfg['reference_run'] if 'reference_run' in cfg else root
    truth = read(data/'private/truth.json')
    index = {r['id']:r for r in truth['queries']}
    require(len(index)==len(truth['queries'])==len(ids) and set(ids)==set(index),'Truth coverage differs')
    y,day,scene = [np.array([index[i][name] for i in ids]) for name in ('y','day','scene')]
    require(set(y)==set(range(len(truth['roster']))),'Missing development device')
    subsets = {'all':np.ones(len(y),bool)}
    for field in (day,scene):
        subsets.update({str(v):field==v for v in np.unique(field)})
    rows,devices,pairs,changes = [],[],[],[]
    joint,conditional,collision,rivals,openings,claims = [],[],[],[],[],[]
    for path in cfg['paths']:
        previous = {}
        last = 0
        for n in cfg['stages']:
            p,s = results[path,n]
            known = y<n
            hit = p==y
            for j,arm in enumerate(ARMS):
                a = s[:,j]>=0
                if cfg.get('verifier') in ('paired','preamble','drift','tails','response','rival','fusion','quality','shared_negative','transition','cohort','standalone','spectral','admission','order','removal','endpoint','revocation','handover','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive','precision','twins','calendar','calibration'):
                    conditional.append(dict(path=path,n=n,arm=arm,**triage(y,n,p,s[:,j])))
                for label,m in subsets.items():
                    prior = previous.get((label,arm))
                    out = metrics(y[m],n,p[m],s[m,j],truth['near'][str(n)],last,prior,cfg['stages'][-1])
                    if 'aligned_run' in cfg and label=='all':
                        from .aligned_score import low_far
                        out['correct_at_far10']=low_far(y,n,hit,s[:,j])
                    rows.append(dict(path=path,n=n,arm=arm,subset=label,**out))
                    previous[label,arm] = a[m],hit[m]
                for c,name in enumerate(truth['roster']):
                    m = y==c
                    role = ('old' if c<6 else 'history' if c<last else 'batch' if c<n
                            else 'future' if c<cfg['stages'][-1] else 'permanent')
                    devices.append(dict(path=path,n=n,arm=arm,tx=name,role=role,count=int(m.sum()),
                       B=float(hit[m].mean()) if c<n else None,A=float((hit&a)[m].mean()) if c<n else None,
                       C=float(a[m].mean()),R=float((~a)[m].mean()) if c>=n else None))
                for control in ([a for a in ARMS if a!=PRIMARY]
                                if arm==PRIMARY else []):
                    b = s[:,ARMS.index(control)]>=0
                    pairs.append(dict(path=path,n=n,arm=arm,control=control,
                        corrected_accept=int((known&hit&a&~b).sum()),lost_accept=int((known&hit&b&~a).sum()),
                        prevented_wrong=int((known&~hit&~a&b).sum()),added_wrong=int((known&~hit&a&~b).sum()),
                        **unknown_changes(known,a,b)))
            if cfg.get('verifier') in ('response','rival'):
                rivals.extend(response_pairs(root/path/f'pred-{n}.npz',ids,path,n,y,p,ARMS))
            if cfg.get('verifier')=='rival':
                with np.load(root.parent/cfg['response_ref']/path/f'pred-{n}.npz',allow_pickle=False) as ref:
                    require(np.array_equal(ref['ids'],ids) and np.array_equal(ref['y'],p)
                            and str(ref['split'])==cfg['splits'][cfg['stages'].index(n)],'Different r14 control')
                    for tag,which in [('ordinary_freq','ordinary_freq'),(PRIMARY,'ordinary_update'),
                                      (PRIMARY,'response_update')]:
                        a = s[:,ARMS.index(tag)]>=0
                        b = ref['score'][:,list(ref['arms']).index(which)]>=0
                        pairs.append(dict(path=path,n=n,arm=tag,control='r14_'+which,
                            corrected_accept=int((known&hit&a&~b).sum()),lost_accept=int((known&hit&b&~a).sum()),
                            prevented_wrong=int((known&~hit&~a&b).sum()),added_wrong=int((known&~hit&a&~b).sum()),
                            **unknown_changes(known,a,b)))
            if cfg.get('verifier')=='tails':
                for ref_id,controls in [(cfg['drift_parent'],['base_offset','offset_update']),
                                        (cfg['bias_reference'],['agreement_update','omit_update'])]:
                    with np.load(root.parent/ref_id/path/f'pred-{n}.npz',allow_pickle=False) as ref:
                        require(np.array_equal(ref['ids'],ids) and np.array_equal(ref['y'],p)
                                and str(ref['split'])==cfg['splits'][cfg['stages'].index(n)],
                                'Unmatched registration comparison')
                        for control in controls:
                            b = ref['score'][:,list(ref['arms']).index(control)]>=0
                            if control=='base_offset':
                                require(np.array_equal(b,s[:,0]>=0),'Original global control changed')
                            a = s[:,ARMS.index(PRIMARY)]>=0
                            pairs.append(dict(path=path,n=n,arm=PRIMARY,control=ref_id[-3:]+'_'+control,
                               corrected_accept=int((known&hit&a&~b).sum()),lost_accept=int((known&hit&b&~a).sum()),
                               prevented_wrong=int((known&~hit&~a&b).sum()),added_wrong=int((known&~hit&a&~b).sum()),
                               **unknown_changes(known,a,b)))
            if cfg.get('verifier')=='drift':
                with np.load(root.parent/cfg['drift_parent']/path/f'pred-{n}.npz',allow_pickle=False) as f:
                    require(np.array_equal(f['ids'],ids) and np.array_equal(f['y'],p),'Different control rows')
                    original = f['score'][:,list(f['arms']).index('offset_update')]
                    require(np.array_equal(original>=0,s[:,0]>=0),'Preceding decisions changed')
                collision.extend(collisions(root/path/f'pred-{n}.npz',ids,path,n,y,p,s,
                                            truth['near'][str(n)],cfg['stages'][-1],ARMS))
            if cfg.get('verifier')=='r20':
                with np.load(root.parent/cfg['gate_run']/path/f'pred-{n}.npz',allow_pickle=False) as ref:
                    require(np.array_equal(ids,ref['ids']) and str(ref['split'])==cfg['splits'][cfg['stages'].index(n)],
                            'R06 ID mismatch')
                    old = ref['y']
                    previous_gate = ref['score'][:,list(ref['arms']).index('joint_guard')]
                    require(np.array_equal(previous_gate,s[:,0]),'R06 gate changed under R20')
                with np.load(data/path/f'pred-{n}.npz',allow_pickle=False) as original:
                    require(np.array_equal(ids,original['ids']) and np.array_equal(old,original['y']),
                            'R42 candidate reference differs')
                for gate in ('same_r06',PRIMARY):
                    accepted = s[:,ARMS.index(gate)]>=0
                    for who,candidate in [('R42',old),('R20',p)]:
                        correct = candidate==y
                        joint.append(dict(path=path,n=n,gate=gate,head=who,
                            B=macro(y,known,correct),A=macro(y,known,accepted&correct),
                            W=macro(y,known,accepted&~correct),R=macro(y,~known,~accepted),
                            total_known=int(known.sum()),net_correct=int((accepted&correct).sum()),
                            gain_vs_R42=int((known&accepted&correct&(old!=y)).sum()),
                            loss_vs_R42=int((known&accepted&~correct&(old==y)).sum()),
                            total_disagreements=int((known&(candidate!=old)).sum())))
            elif data!=root and cfg.get('verifier') not in ('standalone','spectral','admission','order','removal','endpoint','revocation','handover','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive','precision','twins','calendar','calibration'):
                with np.load(data/path/f'pred-{n}.npz',allow_pickle=False) as f:
                    require(np.array_equal(ids,f['ids']) and np.array_equal(p,f['y']),'R42 baseline mismatch')
                    for control in ('cosine','robust_local'):
                        b = f['score'][:,list(f['arms']).index(control)]>=0
                        a = s[:,ARMS.index(PRIMARY)]>=0
                        pairs.append(dict(path=path,n=n,arm=PRIMARY,control='r02_'+control,
                            corrected_accept=int((known&hit&a&~b).sum()),lost_accept=int((known&hit&b&~a).sum()),
                            prevented_wrong=int((known&~hit&~a&b).sum()),added_wrong=int((known&~hit&a&~b).sum()),
                            **unknown_changes(known,a,b)))
            if cfg.get('comparison_run'):
                with np.load(root.parent/cfg['comparison_run']/path/f'pred-{n}.npz',allow_pickle=False) as ref:
                    require(np.array_equal(ids,ref['ids']) and np.array_equal(p,ref['y'])
                            and str(ref['split'])==cfg['splits'][cfg['stages'].index(n)],'Comparison is not paired')
                    b = ref['score'][:,list(ref['arms']).index('open_update')]>=0
                    a = s[:,ARMS.index(PRIMARY)]>=0
                    pairs.append(dict(path=path,n=n,arm=PRIMARY,control='r03_open_update',
                        corrected_accept=int((known&hit&a&~b).sum()),lost_accept=int((known&hit&b&~a).sum()),
                        prevented_wrong=int((known&~hit&~a&b).sum()),added_wrong=int((known&~hit&a&~b).sum()),
                        **unknown_changes(known,a,b)))
            if last and cfg.get('verifier') in ('transition','cohort','standalone','spectral','admission','order','removal','endpoint','revocation','handover','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive','precision','twins','calendar','calibration'):
                row,events = opening_rows(root,path,n,last,ids,y,p,s,results,ARMS,truth['roster'],cfg['stages'][-1],
                                          cohort=cfg['verifier'] in ('cohort','spectral','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive','precision','twins','calendar','calibration'),
                                          separate=cfg['verifier'] in ('standalone','spectral','admission','order','removal','endpoint','revocation','handover','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive','precision','twins','calendar','calibration'),
                                          entry=cfg['verifier'] in ('admission','order','removal','endpoint','revocation','handover'),
                                          reordered=cfg['verifier']=='order')
                openings.extend(row)
                claims.extend(events)
            if last and cfg.get('verifier')=='expansion':
                with np.load(root/path/f'pred-{n}.npz',allow_pickle=False) as current:
                    win,gain = current['evidence'][:,-2:].T
                before = results[path,last][1][:,ARMS.index(PRIMARY)]>=0
                opening = ~before & (s[:,ARMS.index('refresh')]>=0)
                gate = (win>=0)&(gain>=0)
                accept = s[:,ARMS.index(PRIMARY)]>=0
                require(np.array_equal(~before&accept, opening&gate),'Expansion outside authorized local region')
                masks = dict(permanent=y>=cfg['stages'][-1],future=(y>=n)&(y<cfg['stages'][-1]),
                             batch=(y>=last)&(y<n),historical=y<last)
                for name,m in masks.items():
                    changes.append(dict(path=path,n=n,role=name,count=int(m.sum()),
                       proposed=int((m&opening).sum()),blocked_old_winner=int((m&opening&(win<0)).sum()),
                       blocked_gain=int((m&opening&(win>=0)&(gain<0)).sum()),opened=int((m&opening&gate).sum()),
                       opened_as_new=int((m&opening&gate&(p>=last)).sum()),
                       lost_correct=int((m&opening&~gate&hit).sum()),gained_correct=int((m&opening&gate&hit).sum())))
            last = n
    overlap,quality_rows,shared_rows,persistent = [],[],[],[]
    # Only legacy classifiers have two independent sets of nominations.
    dual = 'raw' in cfg['paths'] and 'dura' in cfg['paths']
    for n in (cfg['stages'] if dual else []):
        r,rs = results['raw',n]
        d,ds = results['dura',n]
        if cfg.get('verifier') in ('quality','shared_negative','transition','cohort'):
            with np.load(root.parent/cfg['fusion_ref']/'dura'/f'pred-{n}.npz',allow_pickle=False) as ref:
                require(np.array_equal(ref['ids'],ids) and np.array_equal(ref['y'],d)
                        and str(ref['split'])==cfg['splits'][cfg['stages'].index(n)],'Changed fusion inputs')
                def old(name):
                    return ref['score'][:,list(ref['arms']).index(name)]>=0
                for name in (('mean','joint') if cfg['verifier']=='quality' else ('joint',)):
                    require(np.array_equal(old(name),ds[:,ARMS.index(name)]>=0),'Frozen comparison changed')
                if cfg.get('verifier') in ('transition','cohort'):
                    require(np.array_equal(old('joint_update'),ds[:,ARMS.index('joint_update')]>=0),
                            'Original dynamic benchmark changed')
                a,b = old('raw_only'),old('restored_only')
                for path,pred in [('raw',r),('dura',d)]:
                    k = y<n
                    hit = pred==y
                    accept = ds[:,ARMS.index(PRIMARY)]>=0
                    for control in ('joint_update','change_update','restored_update'):
                        other = old(control)
                        pairs.append(dict(n=n,path=path,arm=PRIMARY,control='r16_'+control,
                            corrected_accept=int((k&hit&accept&~other).sum()),lost_accept=int((k&hit&~accept&other).sum()),
                            prevented_wrong=int((k&~hit&~accept&other).sum()),added_wrong=int((k&~hit&accept&~other).sum()),
                            **unknown_changes(k,accept,other)))
        if cfg.get('verifier')=='cohort':
            with np.load(root.parent/cfg['transition_ref']/'dura'/f'pred-{n}.npz',allow_pickle=False) as f:
                require(np.array_equal(ids,f['ids']) and np.array_equal(d,f['y']) and
                        str(f['split'])==cfg['splits'][cfg['stages'].index(n)],'Mismatched opening reference')
                accepted = f['score'][:,list(f['arms']).index('event_odds')]>=0
            with np.load(root/'dura'/f'pred-{n}.npz',allow_pickle=False) as f:
                h = f['evidence'][:,:n]
                winner = h.argmax(1)
            with np.load(root/'dura'/f'verifier-{n}.npz',allow_pickle=False) as f:
                incoming = f['bias'][-n:]
            for c in range(n):
                m = winner==c
                for label,which in [('fixed',y>=cfg['stages'][-1]),('hit',d==y),('miss',(y<n)&(d!=y))]:
                    for flag in [True,False]:
                        mask = m&which&(accepted==flag)
                        persistent.append(dict(n=n,tx=truth['roster'][c],incoming=float(incoming[c]),
                            group=label,r19_accepted=flag,count=int(mask.sum()),
                            **{key:int((mask&(ds[:,j]>=0)).sum()) for j,key in enumerate(ARMS)}))
        if cfg.get('verifier')=='shared_negative':
            eligible = y>=cfg['stages'][-1]
            for c in np.unique(y[eligible]):
                mask = y==c
                both = mask&a&b
                shared_rows.append(dict(n=n,tx=truth['roster'][c],count=int(mask.sum()),
                    both=int(both.sum()),raw=int((mask&a).sum()),dura=int((mask&b).sum()),
                    **{name:int((both&(rs[:,j]>=0)).sum()) for j,name in enumerate(ARMS)}))
        if cfg.get('verifier')=='quality':
            with np.load(root/'dura'/f'pred-{n}.npz',allow_pickle=False) as f:
                require(np.array_equal(ids,f['ids']) and f['evidence'].shape==(len(y),6*n),'Bad gate rows')
                level = f['evidence'][:,:n].mean(1)
                require(((level>=0)&(level<=1)).all(),'Invalid mixing weights')
            for label,m in subsets.items():
                for role,which in [('known',y<n),('unknown',y>=n),('permanent',y>=cfg['stages'][-1])]:
                    mask = m&which
                    if not mask.any():
                        continue
                    quality_rows.append(dict(n=n,subset=label,role=role,count=int(mask.sum()),
                       mean_weight=macro(y,mask,level),raw_favored=macro(y,mask,level<.5),
                       raw_accept=macro(y,mask,a),restored_accept=macro(y,mask,b),
                       fixed_accept=macro(y,mask,ds[:,5]>=0),packet_accept=macro(y,mask,ds[:,6]>=0),
                       pair_accept=macro(y,mask,ds[:,7]>=0)))
        if cfg.get('verifier')=='fusion':
            for path,name in [('raw','raw_only'),('dura','restored_only')]:
                with np.load(root.parent/cfg['response_ref']/path/f'pred-{n}.npz',allow_pickle=False) as ref:
                    require(np.array_equal(ref['ids'],ids) and np.array_equal(ref['y'],results[path,n][0])
                            and str(ref['split'])==cfg['splits'][cfg['stages'].index(n)],'Different reference')
                    baseline = ref['score'][:,list(ref['arms']).index('ordinary_freq')]
                    require(np.array_equal(baseline>=0,rs[:,ARMS.index(name)]>=0),'Single-path anchor changed')
            a,b = [rs[:,ARMS.index(name)]>=0 for name in ['raw_only','restored_only']]
        if cfg.get('verifier') in ('fusion','quality','shared_negative','transition','cohort'):
            for role,m in [('known',y<n),('unknown',y>=n),('permanent',y>=cfg['stages'][-1]),
                           ('restored_hit',d==y),('restored_miss',(y<n)&(d!=y))]:
                for event,u in [('both',a&b),('neither',~a&~b),('raw_only',a&~b),('restored_only',~a&b)]:
                    mask = m&u
                    accepted = {name:int((mask&(rs[:,ARMS.index(name)]>=0)).sum())
                                for name in ARMS}
                    overlap.append(dict(n=n,role=role,event=event,total=int(m.sum()),count=int(mask.sum()),
                                        **accepted))
        for j,arm in enumerate(ARMS):
            good = lambda pred,s: np.where(y<n,(y==pred)&(s[:,j]>=0),s[:,j]<0)
            u,v = good(r,rs),good(d,ds)
            pairs.append(dict(path='dura',n=n,arm=arm,control='raw_same_arm',
                        known_gain=int(((y<n)&v&~u).sum()),known_loss=int(((y<n)&u&~v).sum()),
                        unknown_gain=int(((y>=n)&v&~u).sum()),unknown_loss=int(((y>=n)&u&~v).sum())))
    passed = development_p0(rows, PRIMARY, cfg['paths'], cfg['stages'])
    out = root/'summary'
    out.mkdir()
    write(out/'metrics.json',rows)
    write(out/'devices.json',devices)
    write(out/'pairs.json',pairs)
    costs = {p:read((root.parent/cfg['classifier_ref'] if 'classifier_ref' in cfg else root)/p/'complete.json')
             for p in cfg['paths']}
    if cfg.get('classifier')=='R88':
        costs['osr'] = read(root/'osr/complete.json')
        ground=cfg.get('predictive_model') in ('named_ground','named_spread')
        record=dict(model=cfg['verifier'],new_source_fit=ground,
              source_iq=False,source_packet_features=False,frozen_table=cfg['axis_ref'],
              table_bytes=4448,bridge='frozen C8',support_only_metric=True,
              classifier='R88/neighbor',classifier_ref=cfg['classifier_ref'],
              predictive_model=cfg.get('predictive_model'))
        if ground:
            record.update(source_iq_scope='Phase2 only',ground_L_s_iq=True,
                          ground={arm:read(root/arm/'complete.json') for arm in methods(cfg)[0][-2:]})
        write(out/'source.json',record)
    elif cfg.get('verifier') in ('standalone','spectral','admission','order','removal','endpoint','revocation','handover','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive','precision','twins','calendar','calibration'):
        from .join_outputs import diagnostics,retention
        costs['osr'] = read(root/'osr/complete.json')
        if 'classifier_ref' in cfg:
            write(out/'retention.json',retention(root,cfg,ids,y,results,truth['roster'],ARMS))
        if cfg['verifier'] in ('tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive','precision','twins','calendar','calibration'):
            from .join_outputs import common_errors
            write(out/'common.json',common_errors(root,cfg,ids,y,results,truth['roster'],ARMS))
        training = root if cfg['verifier'] in ('spectral','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive','precision','twins','calendar','calibration') else root.parent/cfg['fusion_ref']
        if cfg['verifier']=='calibration':
            training = root.parent/cfg['calendar_ref']
        if cfg['verifier']=='handover':
            from .join_outputs import handovers
            write(out/'handover.json',handovers(root,cfg,ids,y,results,truth['roster'],ARMS))
        if cfg['verifier'] in ('revocation','handover'):
            from .join_outputs import revocations
            training = root.parent/cfg['spectral_ref']
            write(out/'revocations.json',revocations(root,cfg,ids,y,results,truth['roster'],ARMS))
        if cfg['verifier'] in ('order','removal','endpoint'):
            training = root.parent/cfg['spectral_ref']
        if cfg['verifier']=='admission':
            from .join_outputs import entry_causes
            training = root.parent/cfg['spectral_ref']
            write(out/'entry.json',entry_causes(root,cfg,ids,y,results,ARMS))
        write(out/'components.json',diagnostics(root,cfg,ids,y,results))
        if cfg['verifier']=='identity_guard':
            write(out/'source.json',dict(model=cfg['verifier'],new_source_fit=False,source_iq=False,
                  source_packet_features=False,frozen_table=cfg['axis_ref'],table_bytes=4448,
                  bridge='frozen C8',moments=cfg['day_ref'],
                  day_bytes=(root.parent/cfg['day_ref']/'day_axes.npz').stat().st_size))
        elif cfg['verifier']=='day_subspace':
            write(out/'source.json',dict(model=cfg['verifier'],new_source_fit=False,
                  source_iq=False, source_packet_features=False, frozen_table=cfg['axis_ref'],
                  table_bytes=4448, bridge='frozen C8', moments=cfg['precision_ref'],
                  day_bytes=(root/'day_axes.npz').stat().st_size))
        elif cfg['verifier'] in ('registration_wccn','versioned_admission','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive'):
            write(out/'source.json',dict(model=cfg['verifier'],new_source_fit=False,
                  source_iq=False,source_packet_features=False,frozen_table=cfg['axis_ref'],
                  table_bytes=4448,bridge='frozen C8',support_only_metric=True))
        elif cfg['verifier']=='compact_bank':
            write(out/'source.json',dict(model='compact_bank',new_source_fit=False,
                  source_iq=False,source_packet_features=False,source_mean_float32=4288,
                  summary_bytes=costs['osr']['summary_bytes'],controls_at_scoring=cfg['relative_ref']))
        else:
            write(out/'source.json',dict(paired=read(training/'source-paired/frozen.json')))
    if persistent:
        write(out/'persistent.json',persistent)
    if openings:
        write(out/'openings.json',openings)
        write(out/'claims.json',claims)
    if shared_rows:
        write(out/'shared.json',shared_rows)
    if quality_rows:
        write(out/'quality.json',quality_rows)
    if overlap:
        write(out/'overlap.json',overlap)
        source_root = root.parent/cfg['fusion_ref'] if cfg.get('verifier') in ('transition','cohort') else root
        write(out/'source.json',dict(paired=read(source_root/'source-paired/frozen.json')))
    if rivals:
        write(out/'rivals.json',rivals)
    if collision:
        write(out/'collision.json',collision)
    if conditional:
        write(out/'triage.json',conditional)
    if joint:
        write(out/'joint.json',joint)
    if changes:
        write(out/'changes.json',changes)
    if cfg.get('verifier') in ('transfer','representation','exposure','contrast','preamble','drift','response','rival'):
        write(out/'source.json',{path:read(root/('source-'+path)/'frozen.json') for path in cfg['paths']})
    write(out/'status.json',dict(complete=True,development_only=True,primary=PRIMARY,joint_verifier=bool(overlap),
         candidate_conditioned=bool(cfg.get('named_verification')),
         P0_development=passed,P0_subsets=list(P0_SUBSETS),independent_confirmation=False,queries=len(ids),predictions=len(results),
         costs=costs,classifier_ref=cfg.get('classifier_ref'),
         builder=read(root.parent/cfg['aligned_run']/'open_capsule/manifest.json')
                 if 'aligned_run' in cfg else read(data/'built.json')))
    print('SCORED',len(ids),len(rows),passed,flush=True)


if __name__=='__main__':
    import sys
    cfg = read(sys.argv[1] if len(sys.argv)>1 else 'configs/osr_r01.json')
    score(Path.cwd().parents[1]/'runs'/cfg['run_id'],cfg)
