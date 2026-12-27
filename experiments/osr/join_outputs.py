"""Evaluation only. Join completed, independent outputs on opaque IDs and enrolled names."""
import numpy as np

from experiments.pamf_phase2_practical.io import read,require
from .portable import ARMS,PRIMARY,SPACE
from .r17_adapter import VERSION


def join(g,f,split,arms=ARMS):
    """No candidate confidence or category affects the membership margins."""
    ids,names = g['ids'],g['names']
    n = len(names)
    require(len(set(ids))==len(ids) and len(set(names))==n and np.array_equal(ids,f['ids'])
            and str(g['split'])==str(f['split'])==split,'Different query IDs or splits')
    require(set(f['names'])==set(names) and len(f['names'])==n,'Different enrollment sets')
    index = np.array([names.tolist().index(name) for name in f['names']])
    z,y,s = f['logits'],f['y'],g['score']
    require(z.shape==(len(ids),n) and np.isfinite(z).all() and np.array_equal(z.argmax(1),y)
            and tuple(g['arms'])==arms and s.shape==(len(ids),len(arms)) and np.isfinite(s).all(),
            'Malformed completed outputs')
    return index[y],s


def join_r88(g,f,split,arms):
    """Join the frozen S0Q0 main decision, including SCALR's own tie breaking."""
    ids,names,s = g['ids'],g['names'],g['score']
    y = f['y']
    require(set(f)=={'y','ids','names','split','arm'} and str(f['arm'])=='neighbor'
            and len(set(ids))==len(ids) and len(set(names))==len(names)
            and np.array_equal(ids,f['ids']) and np.array_equal(names,f['names'])
            and str(g['split'])==str(f['split'])==split,'Different R88 episode or arm')
    require(y.dtype.kind in 'iu' and y.shape==ids.shape and ((y>=0)&(y<len(names))).all()
            and tuple(g['arms'])==arms and s.shape==(len(ids),len(arms)) and np.isfinite(s).all(),
            'Malformed R88 decision or membership')
    return y,s


def classifier_root(root,cfg):
    return root.parent/cfg['classifier_ref'] if 'classifier_ref' in cfg else root


def verify_outputs(root,cfg):
    heads = classifier_root(root,cfg)
    if cfg['verifier']=='calibration':
        from .calibration import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='calendar':
        from .calendar import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='twins':
        from .twins import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='precision':
        from .precision import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='compact_bank':
        from .compact_predict import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='versioned_admission':
        from .versioned_admission import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='device_predictive':
        from .device_predictive import resolve
        model=resolve(cfg)
        space,arms=model.SPACE,model.ARMS
        groups = 4
    elif cfg['verifier']=='pair_interaction':
        from .pair_interaction import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='support_influence':
        from .support_influence import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='cohort_offset':
        from .cohort_offset import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='cohort_preference':
        from .cohort_preference import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='cohort_agreement':
        from .cohort_agreement import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='transfer_strength':
        from .transfer_strength import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='crossed_strength':
        from .crossed_strength import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='identity_mixture':
        from .identity_mixture import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='gallery_projection':
        from .gallery_projection import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='witness_persistence':
        from .witness_persistence import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='branch_correlation':
        from .branch_correlation import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='conditional_recovery':
        from .conditional_recovery import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='reciprocal_review':
        from .reciprocal_review import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='local_exposure':
        from .local_exposure import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='template_exposure':
        from .template_exposure import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='orbit_kernel':
        from .orbit_kernel import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='family_agreement':
        from .family_agreement import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='identity_guard':
        from .identity_guard import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='day_subspace':
        from .day_subspace import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='registration_wccn':
        from .registration_wccn import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='axis_transfer':
        from .axis_transfer import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='cycle_pair':
        from .cycle_pair import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='mirror':
        from .mirror import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='replicates':
        from .replicates import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='slope':
        from .slope import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='signature':
        from .signature import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='conditional':
        from .conditional import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='competition':
        from .competition import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='support_transfer':
        from .support_transfer import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='crossfield':
        from .crossfield import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='ranking':
        from .ranking import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='profile':
        from .profile import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='relative':
        from .relative import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='tangent':
        from .tangent import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='window':
        from .window import SPACE as space,ARMS as arms
        groups = 4
    elif cfg['verifier']=='handover':
        from .handover import SPACE as space,ARMS as arms
        groups = 2
    elif cfg['verifier']=='revocation':
        from .revocation import SPACE as space,ARMS as arms
        groups = 2
    elif cfg['verifier']=='endpoint':
        from .endpoint import SPACE as space,ARMS as arms
        groups = 2
    elif cfg['verifier']=='removal':
        from .removal import SPACE as space,ARMS as arms
        groups = 2
    elif cfg['verifier']=='order':
        from .order import SPACE as space,ARMS as arms
        groups = 2
    elif cfg['verifier']=='admission':
        from .admission import SPACE as space,ARMS as arms
        groups = 2
    elif cfg['verifier']=='spectral':
        from .spectral import SPACE as space,ARMS as arms
        groups = 4
    else:
        space,arms,groups = SPACE,ARMS,1
    records = {}
    r88 = cfg.get('classifier')=='R88'
    if r88:
        require(cfg['paths']==['practical'] and cfg['input_path']=='S0Q0' and
                cfg['r88_run']=='20261227-phase2-scalr-neighbor-mix03-s2026092701-r88' and
                cfg['r88_commit']=='7b9fa1594d96b9d6394f2f081669e4c3a7d52959','Unexpected R88 source')
    for path in ['osr',*cfg['paths']]:
        a = read((root if path=='osr' else heads)/path/'complete.json')
        if r88 and path!='osr':
            release = root.parents[1]/'releases'/(cfg['r88_run']+'-release')
            require(a['input_path']=='S0Q0' and a['release']==str(release),'Wrong R88 release')
        require(a['path']==path and a['module']==(space if path=='osr' else 'R88/neighbor' if r88 else VERSION)
                and a['model_seed']==cfg['seed'] and a['parent']==cfg['parent'] and not a['query_fit']
                and not a['truth_read'] and [r['split'] for r in a['records']]==cfg['splits'],
                'Missing or incompatible independent output')
    ids,names = None,[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as g:
            if ids is None:
                ids = g['ids']
            require(str(g['space'])==space and len(g['names'])==n and g['names'].tolist()[:len(names)]==names
                    and np.array_equal(ids,g['ids']) and g['evidence'].shape==(len(ids),groups*n)
                    and 'logits' not in g and 'y' not in g,'Broken independent gate')
            names = g['names'].tolist()
            for path in cfg['paths']:
                with np.load(heads/path/f'pred-{n}.npz',allow_pickle=False) as f:
                    if r88:
                        records[path,n] = join_r88(g,f,sid,arms)
                        if cfg.get('named_verification'):
                            model.verify_bound(root/'osr',n,g,records[path,n][0])
                        continue
                    require(str(f['version'])==VERSION and str(f['arm'])==('B_R' if n==6 else 'full')
                            and 'score' not in f,'Unexpected classifier')
                    records[path,n] = join(g,f,sid,arms)
    return ids,records


def diagnostics(root,cfg,ids,y,results):
    """Evidence before concatenation is diagnostic only. The gate never sees it."""
    heads = classifier_root(root,cfg)
    if cfg['verifier']=='calibration':
        from .calibration import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='calendar':
        from .calendar import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='twins':
        from .twins import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='precision':
        from .precision import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='compact_bank':
        from .compact_predict import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='versioned_admission':
        from .versioned_admission import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='device_predictive':
        from .device_predictive import resolve
        model=resolve(cfg)
        arms,primary=model.ARMS,model.PRIMARY
    elif cfg['verifier']=='pair_interaction':
        from .pair_interaction import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='support_influence':
        from .support_influence import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='cohort_offset':
        from .cohort_offset import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='cohort_preference':
        from .cohort_preference import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='cohort_agreement':
        from .cohort_agreement import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='transfer_strength':
        from .transfer_strength import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='crossed_strength':
        from .crossed_strength import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='identity_mixture':
        from .identity_mixture import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='gallery_projection':
        from .gallery_projection import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='witness_persistence':
        from .witness_persistence import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='branch_correlation':
        from .branch_correlation import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='conditional_recovery':
        from .conditional_recovery import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='reciprocal_review':
        from .reciprocal_review import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='local_exposure':
        from .local_exposure import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='template_exposure':
        from .template_exposure import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='orbit_kernel':
        from .orbit_kernel import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='family_agreement':
        from .family_agreement import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='identity_guard':
        from .identity_guard import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='day_subspace':
        from .day_subspace import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='registration_wccn':
        from .registration_wccn import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='axis_transfer':
        from .axis_transfer import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='cycle_pair':
        from .cycle_pair import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='mirror':
        from .mirror import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='replicates':
        from .replicates import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='slope':
        from .slope import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='signature':
        from .signature import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='conditional':
        from .conditional import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='competition':
        from .competition import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='support_transfer':
        from .support_transfer import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='crossfield':
        from .crossfield import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='ranking':
        from .ranking import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='profile':
        from .profile import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='relative':
        from .relative import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='tangent':
        from .tangent import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='window':
        from .window import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='handover':
        from .handover import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='revocation':
        from .revocation import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='endpoint':
        from .endpoint import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='removal':
        from .removal import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='order':
        from .order import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='admission':
        from .admission import ARMS as arms,PRIMARY as primary
    elif cfg['verifier']=='spectral':
        from .spectral import ARMS as arms,PRIMARY as primary
    else:
        arms,primary = ARMS,PRIMARY
    rows = []
    for n in cfg['stages']:
        for path in cfg['paths']:
            p,s = results[path,n]
            with np.load(heads/path/f'pred-{n}.npz',allow_pickle=False) as f:
                z,h = f['logits'],f['raw_scores']
                require(np.array_equal(ids,f['ids']) and z.shape==h.shape,'Broken pre-composition fields')
                if n>6:
                    require(np.all(z[:,6:].max(1)==0.),'Unexpected new-group normalization')
                for label,mask in [('hit',p==y),('miss',(y<n)&(p!=y)),('unknown',y>=n)]:
                    if mask.any():
                        rows.append(dict(path=path,n=n,group=label,count=int(mask.sum()),
                            accepted=int((mask&(s[:,arms.index(primary)]>=0)).sum()),
                            pre_peak=float(h[mask].max(1).mean()),post_peak=float(z[mask].max(1).mean()),
                            zero_post_peak=int((z[mask].max(1)==0).sum()),
                            valid=float(f['valid'][mask].mean()) if n>6 else None))
    return rows


def retention(root,cfg,ids,y,results,roster,arms):
    # Score-side decomposition only, on a registered panel with identical query IDs.
    window = cfg['verifier'] in ('window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive','precision','twins','calendar','calibration')
    reference = root.parent/cfg['admission_ref'] if window else classifier_root(root,cfg)
    rows = []
    intersection = np.ones(len(ids),bool)
    for n in cfg['stages']:
        now = results['dura',n][1]
        if cfg['verifier']=='removal':
            require(((now[:,3:4]<0)|(now[:,4:]>=0)).all() and
                    ((now[:,5:]<0)|(now[:,4:5]>=0)).all(), 'Non-nested rescue decisions')
        if cfg['verifier']=='endpoint':
            with np.load(root.parent/cfg['removal_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as old_row:
                require(np.array_equal(ids,old_row['ids']) and
                        np.array_equal(now[:,4]>=0,old_row['score'][:,7]>=0) and
                        ((now[:,5:]<0)|(now[:,4:5]>=0)).all() and
                        ((now[:,5]<0)|(now[:,7]>=0)).all(),'Inconsistent template rechecks')
        if cfg['verifier'] in ('order','removal','endpoint'):
            with np.load(root.parent/cfg['admission_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as ctl:
                require(np.array_equal(ids,ctl['ids']) and
                        np.array_equal(now[:,:4]>=0,ctl['score'][:,[0,1,2,5]]>=0),
                        'Actual-order baselines changed')
        with np.load(reference/'osr'/f'pred-{n}.npz',allow_pickle=False) as old:
            require(np.array_equal(ids,old['ids']) and str(old['split'])==cfg['splits'][cfg['stages'].index(n)],
                    'Unpaired OSR reference')
            for k in (['quartet','peak_event'] if window else ['joint','event_odds']):
                prior = old['score'][:,old['arms'].tolist().index(k)]
                require(np.array_equal(now[:,arms.index(k)]>=0,prior>=0),'Reference gate decision changed')
            ref = prior>=0
        if window:
            intersection &= now[:,0]>=0
            require(np.all(~intersection|ref),'Baseline containment changed')
        for j in range(len(roster)):
            m = y==j
            role = 'known' if j<n else 'future' if j<cfg['stages'][-1] else 'permanent'
            for flag in (True,False):
                match = m&(ref==flag)
                extra = {}
                if window:
                    extra = {'always':int((match&intersection).sum())}
                    extra.update({'always_'+key:int((match&intersection&(now[:,i]>=0)).sum())
                                  for i,key in enumerate(arms)})
                rows.append(dict(n=n,tx=roster[j],role=role,prior=flag,count=int(match.sum()),**extra,
                            **{arm:int((match&(now[:,i]>=0)).sum()) for i,arm in enumerate(arms)}))
    return rows


def entry_causes(root,cfg,ids,y,results,arms):
    """Extra rejection relative to each global rule, attributed by first eligible stage."""
    out = []
    stages = cfg['stages']
    scores = np.stack([results['dura',n][1] for n in stages])
    winners = []
    for i,n in enumerate(stages):
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(f['ids'],ids),'Unpaired admission rows')
            winners.append(f['evidence'].reshape(len(y),2,n).argmax(-1))
        with np.load(root.parent/cfg['spectral_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as orig:
            require(np.array_equal(orig['ids'],ids) and
                    np.array_equal(orig['score'][:,[0,1,6,7]]>=0,scores[i,:,:4]>=0),
                    'Spectral control decisions changed')
    winners = np.stack(winners)
    for j in (1,3,4,5,6,7):
        g = int(j>=3)
        glob,accepted = scores[:,:,2*g]>=0,scores[:,:,j]>=0
        w = winners[:,:,g]
        for i,n in enumerate(stages):
            for path in cfg['paths']:
                pred = results[path,n][0]
                for hit in (True,False):
                    for b,end in enumerate(stages[:i+1]):
                        begin = stages[b-1] if b else 0
                        m = (y>=begin)&(y<end)&((pred==y)==hit)
                        rejected = m&glob[i]&~accepted[i]
                        never = rejected&~accepted[b:i+1].any(0)
                        budget = never&glob[b]&(w[b]>=begin)
                        missed = never&~glob[b]
                        rival = never&glob[b]&(w[b]<begin)
                        lost = rejected&~never
                        require(rejected.sum()==sum(int(t.sum()) for t in [missed,rival,budget,lost]),
                                'Incomplete first-entry assignment')
                        out.append(dict(path=path,n=n,enrolled=end,arm=arms[j],hit=hit,count=int(m.sum()),
                            extra_reject=int(rejected.sum()),entry_global=int(missed.sum()),entry_old=int(rival.sum()),
                            entry_budget=int(budget.sum()),later_lost=int(lost.sum()),
                            budget_true_winner=int((budget&(w[b]==y)).sum())))
    return out


def revocations(root,cfg,ids,y,results,roster,arms):
    """Truth-side accounting for direct withdrawals and inherited exclusions."""
    rows = []
    floor = np.ones(len(ids),bool)
    for i,n in enumerate(cfg['stages']):
        last = cfg['stages'][i-1] if i else 0
        s = results['dura',n][1]
        r = s[:,4]>=0
        floor &= s[:,2]>=0
        require(np.all(~floor|r),'Control lost an all-global acceptance')
        with np.load(root.parent/cfg['admission_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as original:
            require(np.array_equal(original['ids'],ids) and str(original['split'])==cfg['splits'][i]
                    and np.array_equal(original['score'][:,[0,1,2,3,5]]>=0,s[:,:5]>=0),
                    'Original admission decisions changed')
        for j in range(5,8):
            accept = s[:,j]>=0
            require(not (accept&~r).any(),'Renewal must be a subset of unchanged admission')
            lost = r&~accept
            prev = results['dura',last][1] if last else s
            direct = lost&(prev[:,j]>=0)
            inherited = lost&~direct
            restored = (prev[:,4]>=0)&(prev[:,j]<0)&accept
            for c,tx in enumerate(roster):
                label = 'old' if c<6 else 'history' if c<last else 'batch' if c<n else 'future' if c<cfg['stages'][-1] else 'permanent'
                m = y==c
                count = lambda v:int((m&v).sum())
                rows.append(dict(n=n,arm=arms[j],tx=tx,role=label,count=int(m.sum()),control=count(r),
                     retained=count(accept),always=count(floor),always_removed=count(floor&lost),
                     direct=count(direct),inherited=count(inherited),reopened=count(restored),
                     correct_raw_lost=count(lost&(results['raw',n][0]==y)),
                     correct_dura_lost=count(lost&(results['dura',n][0]==y))))
    return rows


def handovers(root,cfg,ids,y,results,roster,arms):
    rows = []
    for i,n in enumerate(cfg['stages']):
        start = cfg['stages'][i-1] if i else 0
        s = results['dura',n][1]
        with np.load(root.parent/cfg['revocation_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(f['ids'],ids) and str(f['split'])==cfg['splits'][i] and
                    np.array_equal(f['score'][:,:6]>=0,s[:,:6]>=0),'Mismatched old-claim reference')
        base,strict,live,full = (s[:,k]>=0 for k in (4,5,6,7))
        require(not ((strict&~live)|(live&~full)|(full&~base)).any(),'Handover inclusion failed')
        if not i:
            continue
        prev = results['dura',start][1]>=0
        for j in (6,7):
            gain = (s[:,j]>=0)&~strict
            for c,tx in enumerate(roster):
                role = 'old' if c<6 else 'history' if c<start else 'batch' if c<n else 'future' if c<cfg['stages'][-1] else 'permanent'
                mask = y==c
                count = lambda z:int((z&mask).sum())
                rows.append(dict(path='shared',n=n,tx=tx,role=role,arm=arms[j],extra=count(gain),
                    already_live=count(gain&prev[:,j]),reactivated=count(gain&~prev[:,j]),
                    earlier_gain=count(gain&~prev[:,5]&prev[:,j]),increment=count(gain&~live),
                    raw_hit=count(gain&(results['raw',n][0]==y)),
                    dura_hit=count(gain&(results['dura',n][0]==y))))
    return rows


def common_errors(root,cfg,ids,y,results,roster,arms):
    """Score only. Track the exact all-stage, four-way r26 acceptance intersection."""
    common = np.ones(len(ids),bool)
    rows = []
    for i,n in enumerate(cfg['stages']):
        with np.load(root.parent/cfg['window_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            require(str(f['split'])==cfg['splits'][i] and np.array_equal(ids,f['ids']) and
                f['arms'].tolist()[1::2]==['peak_event','middle_event','last_event','first_event'],
                'Wrong window intersection')
            common &= (f['score'][:,1::2]>=0).all(1)
        current = results['dura',n][1]
        if cfg['verifier'] in ('witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive'):
            with np.load(root.parent/cfg['branch_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as ctl:
                idx=[0,1,2,6]
                require(np.array_equal(ids,ctl['ids']) and ctl['arms'][idx].tolist()==list(arms[:4])
                        and np.array_equal(current[:,:4]>=0,ctl['score'][:,idx]>=0),
                        'Frozen R59 PA control changed')
        if cfg['verifier']=='branch_correlation':
            with np.load(root.parent/cfg['conditional_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as ctl:
                idx=[0,1,2,5,7]
                require(np.array_equal(ids,ctl['ids']) and ctl['arms'][idx].tolist()==list(arms[:5])
                        and np.array_equal(current[:,:5]>=0,ctl['score'][:,idx]>=0),
                        'Frozen R58 interventions changed')
        if cfg['verifier']=='conditional_recovery':
            with np.load(root.parent/cfg['review_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as ctl:
                idx=[0,1,2,3,4,7,6]
                require(np.array_equal(ids,ctl['ids']) and ctl['arms'][idx].tolist()==list(arms[:7])
                        and np.array_equal(current[:,:7]>=0,ctl['score'][:,idx]>=0),
                        'Frozen recovery controls changed')
        if cfg['verifier']=='reciprocal_review':
            with np.load(root.parent/cfg['exposure_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as ctl:
                require(np.array_equal(ids,ctl['ids']) and ctl['arms'].tolist()[-2:]==['weighted','weighted_event']
                        and np.array_equal(current[:,:4]>=0,ctl['score'][:,[0,1,6,7]]>=0),
                        'Frozen weighted controls changed')
        if cfg['verifier']=='local_exposure':
            with np.load(root.parent/cfg['exposure_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as ctl:
                require(np.array_equal(ids,ctl['ids']) and ctl['arms'].tolist()[-2:]==['weighted','weighted_event']
                        and np.array_equal(current[:,:6]>=0,ctl['score'][:,[0,1,2,3,6,7]]>=0),
                        'Frozen r55 controls changed')
        if cfg['verifier']=='identity_guard':
            with np.load(root.parent/cfg['day_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as ctl:
                require(np.array_equal(ids,ctl['ids']) and
                        np.array_equal(current[:,:6]>=0,ctl['score'][:,[0,1,2,3,6,7]]>=0),
                        'Frozen r51 controls changed')
        if cfg['verifier']=='versioned_admission':
            with np.load(root.parent/cfg['wccn_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as ctl:
                require(np.array_equal(ids,ctl['ids']) and
                        np.array_equal(current[:,:6]>=0,ctl['score'][:,[0,1,2,3,6,7]]>=0)
                        and np.all(current[:,7]<=current[:,6]) and np.all(current[:,6]<=current[:,5]),
                        'Historical control or nested admission changed')
        if cfg['verifier'] in ('registration_wccn','day_subspace','family_agreement','orbit_kernel','template_exposure','local_exposure'):
            with np.load(root.parent/cfg['axis_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as ctl:
                require(np.array_equal(ids,ctl['ids']) and ctl['arms'].tolist()[4:6]==['center','center_event']
                        and np.array_equal(current[:,:4]>=0,ctl['score'][:,[0,1,4,5]]>=0),
                        'Frozen r47 controls changed')
        if cfg['verifier'] in ('profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank'):
            with np.load(root.parent/cfg['relative_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as ctl:
                require(np.array_equal(ids,ctl['ids']) and
                        np.array_equal(current[:,:4]>=0,ctl['score'][:,[0,1,6,7]]>=0),
                        'Relative baseline changed')
        if cfg['verifier']=='calibration':
            with np.load(root.parent/cfg['calendar_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as ref:
                require(np.array_equal(ids,ref['ids']) and
                        np.array_equal(current[:,:4]>=0,ref['score'][:,[0,1,6,7]]>=0),
                        'Calibration changed raw controls')
        require((~common|(current[:,1]>=0)).all(),'Unpaired comparison')
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            winner = f['evidence'].reshape(len(y),4,n).argmax(2)
        for c,tx in enumerate(roster):
            role = 'known' if c<n else 'future' if c<cfg['stages'][-1] else 'permanent'
            mask = y==c
            for j in (1,3,5,7):
                pick = winner[:,j//2]
                accept = current[:,j]>=0
                count = lambda v:int((mask&v).sum())
                rows.append(dict(n=n,tx=tx,role=role,arm=arms[j],count=int(mask.sum()),common=count(common),
                    kept=count(common&accept),accepted=count(accept),new_error=count((current[:,1]<0)&accept),
                    winner_correct=count(pick==y),same_winner=count(pick==winner[:,0]),
                    common_winner_changed=count(common&(pick!=winner[:,0]))))
    return rows
