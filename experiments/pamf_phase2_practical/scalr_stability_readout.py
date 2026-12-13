"""Read-only paired post-scoring. Run from a released pilot directory; emit aggregates only."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def longitudinal(history,labels,pool,rx):
    """Within a scored cell, follow only identical physical IDs registered earlier."""
    rows = []
    for before,after in ((0,5),(5,10),(10,20)):
        q0,classes,old = history[before]
        q1,now,current = history[after]
        require(classes==now[:len(classes)], 'Previous identity order changed')
        common,i,j = np.intersect1d(q0,q1,return_indices=True)
        require(len(common)==len(q0) and np.all(labels[common]<len(classes)),
                'Previous query cohort is not nested')
        for arm,pred in current.items():
            prior_arm = arm if before or arm=='R42' else 'B_R'
            if before==5 and arm in ('history_old','history_new'):
                # No earlier new cohort at N5. The old-only intervention is
                # exactly history, and the new-only intervention is parallel.
                prior_arm = 'history' if arm=='history_old' else 'parallel'
            prior = old[prior_arm][i]
            latest = pred[j]
            for region,keep in [('old',labels[common]<6),('past_new',labels[common]>=6)]:
                if not keep.any():
                    continue
                a,b,y = prior[keep],latest[keep],labels[common][keep]
                correct,final = a==y,b==y
                rows.append(dict(pool=pool,rx=rx,k=5,previous=before,n=after,arm=arm,
                    cohort=region,query=len(y),before_correct=int(correct.sum()),
                    after_correct=int(final.sum()),retained=int((correct&final).sum()),
                    lost=int((correct&~final).sum()),regained=int((~correct&final).sum()),
                    lost_to_added=int((correct&(b>=len(classes))).sum()),
                    changed=int((a!=b).sum())))
    return rows


def shortlist_rows(pool,rx,n,y,bank,estimates):
    """Conditional group coverage and realized coverage are different quantities."""
    ref = estimates['parallel']
    routed = (ref<6)==(y<6)
    require(bank.shape==(len(y),12),'Missing candidate rows')
    for j,cut in ((0,0),(6,6)):
        ids = bank[:,j:j+5]
        require(np.all((ids>=cut)&(ids<(6 if j==0 else n+6))) and
                np.all(np.diff(np.sort(ids,axis=1),axis=1)>0),'Invalid shortlist')
    require(np.array_equal(ref,np.where(ref<6,bank[:,0],bank[:,6])),'Candidate winner mismatch')
    ranks = np.where((y<6)[:,None],bank[:,:5],bank[:,6:11])
    k = np.where(y<6,bank[:,5],bank[:,11])
    require(np.all((k>=2)&(k<=5)),'Bad candidate width')
    pos = np.where(ranks==y[:,None],np.arange(1,6),6).min(1)
    previous = {5:0,10:5,20:10}[n]
    for label,sel in [('old',y<6),('new',y>=6),('past_new',(y>=6)&(y<6+previous)),
                      ('added',y>=6+previous)]:
        if not sel.any():
            continue
        def count(mask):
            return int((sel&mask).sum())
        base = dict(pool=pool,rx=rx,n=n,cohort=label,query=int(sel.sum()),
                    routed=count(routed),mean_width=float(k[sel].mean()))
        for name,width in [('1',1),('2',2),('3',3),('5',5),('adaptive',k)]:
            base['hit_'+name] = count(pos<=width)
            base['reachable_'+name] = count((pos<=width)&routed)
        require(base['reachable_1']==count(ref==y),'Wrong top-one count')
        for arm,answer in estimates.items():
            if arm in ('R42','guard','URP','stage_veto','r11','both_rank','r12'):
                continue
            good = (ref!=y)&(answer==y)
            yield dict(**base,arm=arm,correct=count(answer==y),from_second=count(good&(pos==2)),
                       from_deep=count(good&(pos>=3)&(pos<=5)),from_beyond=count(good&(pos==6)),
                       lost=count((ref==y)&(answer!=y)))


def boundary_rows(pool,rx,n,y,estimates,restricted,new):
    """Attribute every change to a switch between the same two frozen winners."""
    old = restricted['parallel']
    prior = estimates['parallel']
    past = {5:0,10:5,20:10}[n]
    require(np.all((old>=0)&(old<6)&(new>=6)&(new<6+n)), 'Invalid boundary candidates')
    result = []
    for name,pred in estimates.items():
        if name=='R42':
            continue
        require(np.array_equal(restricted[name],old) and
                np.array_equal(pred,np.where(pred<6,old,new)), 'Boundary changed identities')
        for group,use in [('old',y<6),('past_new',(y>=6)&(y<6+past)),('added',y>=6+past)]:
            if not use.any():
                continue
            possible = (old==y)|(new==y)
            switch = pred!=prior
            def total(mask):
                return int(np.count_nonzero(use&mask))
            result.append(dict(pool=pool,rx=rx,n=n,arm=name,cohort=group,query=int(use.sum()),
                possible=total(possible),baseline=total(prior==y),correct=total(pred==y),
                recoverable=total(possible&(prior!=y)),remaining=total(possible&(pred!=y)),
                corrected=total(switch&(pred==y)),lost=total(switch&(prior==y)),
                null_switch=total(switch&~possible),switched=total(switch),
                old_to_new=total((prior<6)&(pred>=6)),new_to_old=total((prior>=6)&(pred<6))))
    return result


def validity_rows(pool,rx,n,y,estimates,old,new,prob,prevalence):
    """Frozen probability calibration, separately for all records and proposed changes."""
    valid = (y==old)|(y==new)
    require(prob.shape==y.shape and np.all((prob>=0)&(prob<=1)), 'Bad validity probabilities')
    bins = np.minimum((prob*10).astype(int),9)
    prior = estimates['parallel']
    results = []
    for key in ('all','hybrid','uncertain','dual','full'):
        subset = np.ones(len(y),bool) if key=='all' else estimates[key]!=prior
        for j in range(10):
            keep = subset & (bins==j)
            if not keep.any():
                continue
            p,t = prob[keep],valid[keep]
            results.append(dict(pool=pool,rx=rx,n=n,subset=key,bin=j,count=len(p),
                predicted=float(p.sum()),observed=int(t.sum()),sse=float(np.sum((p-t)**2)),
                prior_sse=float(np.sum((prevalence-t)**2))))
    return results


def dump_unit(cfg, rt, root, pool, rx):
    base = Path(rt['data_root'])
    capsule = f"capsules/{pool}/{cfg['mix']}/{rx}"
    manifest = read(base/capsule/'manifest.json')
    cap_id = manifest['capsule_id']
    seed = cfg['seed']
    where = root/pool/rx
    archive = root.parent/cfg['parent']/'tasks'/f"s{seed}-c{rt['capsules'].index(capsule):04d}"
    current = where/'predictions'
    old = archive/'predictions'/rx
    for folder in (current,old):
        closed = read(folder/'complete.json')
        require(closed['status']=='PREDICTIONS_COMPLETE' and closed['truth_read'] is False
                and closed['query_fit'] is False and closed['capsule_id']==cap_id, 'Missing freeze')
        header = read(folder/'predictions.json')
        require(header['capsule']==capsule and header['model_seed']==seed
                and header['capsule_id']==cap_id, 'Wrong prediction source')

    def load_scores(path):
        require(read(path/'complete.json')['status']=='SCORED_COMPLETE','Unfinished score')
        result = read(path/'metrics.json')
        require(result['truth_last'] and not result['target_feedback'] and result['capsule_id']==cap_id
                and result['model_seed']==seed, 'Score context mismatch')
        return result['rows']

    results = load_scores(where/'scores')
    records = load_scores(archive/'scores'/rx)
    expected = {sid for ids in cfg['pools'][pool][rx].values() for sid in ids}
    refs = {r['split_id']: r for r in records if r['arm']=='R42' and r['input_path']=='S0Q0'}
    require(set(r['split_id'] for r in results)==expected and expected<=refs.keys(), 'Wrong split')
    fits = read(current/'fits.json')
    require(len(results)==sum(len(f['arms']) for f in fits),'Score row count mismatch')
    stats, transitions, history, coverage = [], [], {}, []
    boundary,validity = [],[]
    with np.load(base/'score_only'/pool/cfg['mix']/(rx+'.npz')) as truth:
        labels = truth['labels']
    for sid in sorted(expected):
        ref = refs[sid]
        k, n = ref['k'], ref['new_count']
        existing = [r for r in results if r['split_id']==sid]
        require({r['arm'] for r in existing} == set(next(f['arms'] for f in fits if f['split_id']==sid)),
                'Ablation labels differ')
        rows = {'R42':ref, **{r['arm']:r for r in existing}}
        query, estimates, restricted = None, {}, {}
        candidates = None
        for name, row in rows.items():
            require(row['registered_classes']==ref['registered_classes'] and row['input_path']=='S0Q0'
                    and row['k']==k and row['new_count']==n and row['stage']==ref['stage'],
                    'Unmatched registration or input')
            folder = old if name=='R42' else current
            with np.load(folder/row['prediction']) as pred:
                indices = pred['query_indices']
                if query is None:
                    query, y = indices, labels[indices]
                require(np.array_equal(indices,query),'Physical query order differs')
                estimates[name] = pred['predicted_indices']
                if cfg.get('solver')=='shortlist' and n and name=='parallel':
                    candidates = pred['candidates']
                if cfg.get('solver') in ('risk','dual') and n and name=='parallel':
                    candidates = pred['new_restricted_indices']
                    if cfg.get('solver')=='dual':
                        prob = pred['winner_validity']
                if cfg.get('solver') in ('decoupled','counter','gain','persistence','actions','shortlist','risk','dual'):
                    restricted[name] = pred['old_restricted_indices']
            m = row['metrics']
            require(int((estimates[name]==y).sum())==m['correct']
                    and m['class_counts']==ref['metrics']['class_counts'], 'Wrong paired score')
            matrix = np.asarray(m['confusion'])
            count = matrix.sum(1)
            recall = m['class_recall']
            previous = {0:0,5:0,10:5,20:10}[n]
            detail = {axis:{v:[a['count'],a['macro_accuracy']] for v,a in row['by_'+axis].items()}
                      for axis in ('day','scene')}
            detail['class'] = {tx:[int(c),r] for tx,c,r in zip(ref['registered_classes'],count,recall)}
            stats.append(dict(pool=pool,rx=rx,k=k,n=n,arm=name,query=len(y),correct=m['correct'],
                      old=m['old_macro_accuracy'],new=m['new_macro_accuracy'],H=m['H_macro'],
                      F1=m['macro_f1'],floor=m['class_floor'],restricted=row.get('old_restricted_macro'),
                      past_new=np.mean(recall[6:6+previous]) if previous else None,
                      added=np.mean(recall[6+previous:]) if n else None,
                      old_to_new=np.mean(matrix[:6,6:].sum(1)/count[:6]) if n else None,
                      new_to_old=np.mean(matrix[6:,:6].sum(1)/count[6:]) if n else None,
                      detail=detail))
        if cfg.get('solver') in ('persistence','actions','shortlist','risk','dual'):
            history[n] = query,ref['registered_classes'],estimates
        if cfg.get('solver') in ('risk','dual') and n:
            boundary.extend(boundary_rows(pool,rx,n,y,estimates,restricted,candidates))
            if cfg.get('solver')=='dual':
                fit = next(f for f in fits if f['split_id']==sid)
                prevalence = fit['reference']['dual']['support_valid']
                validity.extend(validity_rows(pool,rx,n,y,estimates,restricted['parallel'],
                                              candidates,prob,prevalence))
        if cfg.get('solver')=='shortlist' and n:
            coverage.extend(shortlist_rows(pool,rx,n,y,candidates,estimates))
        contrasts = [('R42',name) for name in estimates if name!='R42']
        controls = [('membership','utility'),('utility','stable'),('local','local_stable'),
                    ('stable','local_stable'),('local_stable','harmonic'),('reference','memory'),
                    ('memory','session'),('local_stable','full'),('reference','full'),
                    ('reference','shrink'),('reference','stable_prior'),('trust','stable_prior'),
                    ('prototype','debias'),('whiten','whiten_debias'),('prototype','whiten')]
        contrasts.extend((a,b) for a,b in controls if a in rows and b in rows)
        if cfg.get('solver')=='decoupled' and n:
            # Each pair changes exactly one factor, except comparisons to full.
            for g in 'RWU':
                contrasts.extend((g+'R'+a, g+'W'+a) for a in 'RW')
                contrasts.extend((g+a+'R', g+a+'W') for a in 'RW')
            for o in 'RW':
                for j in 'RW':
                    contrasts.extend(('R'+o+j,b+o+j) for b in 'WU')
            contrasts.extend([('RRR','RRP'),('RRP','URP'),('URR','URP'),('URW','URP'),
                              ('URP','UPP'),('URP','uniform'),('URP','uncapped'),('URP','full'),
                              ('uniform','full'),('uncapped','full'),('URR','GRR'),('URW','GRW'),
                              ('GRR','full'),('GRW','full'),('RRR','full'),('WWW','full'),
                              ('URR','full')])
        if cfg.get('solver')=='counter' and n:
            contrasts.extend((a,b) for a in ('URP','guard') for b in estimates
                             if b not in ('R42','URP',a))
            contrasts.extend((a,'full') for a in estimates if a not in ('R42','full'))
            contrasts.extend([('raw_veto','veto'),('veto','stage_veto'),('stage','stage_veto')])
            contrasts = list(dict.fromkeys(contrasts))
        if cfg.get('solver')=='gain' and n:
            contrasts.extend((a,b) for a in ('guard','stage_veto','r11') for b in estimates
                             if b not in ('R42',a))
            contrasts.extend((a,'full') for a in estimates if a not in ('R42','full'))
            contrasts.extend([('margin_gain','credible'),('expect','credible'),
                              ('new_rank','both_rank'),('new_rank','rank_gate'),
                              ('switch_rank','rank_gate'),('hard_rank','new_rank')])
            contrasts = list(dict.fromkeys(contrasts))
        if cfg.get('solver')=='persistence' and n:
            contrasts.extend((a,b) for a in ('stage_veto','r12','both_rank','joint')
                             for b in estimates if b not in ('R42',a))
            contrasts.extend((a,'full') for a in estimates if a not in ('R42','full'))
            contrasts.extend([('parallel','joint'),('rank_gate','parallel'),('direct_pair','pair'),
                              ('rx','rx_pair'),('rx','rx_history'),('pair','rx_pair'),
                              ('pair','pair_history'),('history','rx_history'),('history','pair_history')])
            contrasts = list(dict.fromkeys(contrasts))
        if cfg.get('solver')=='actions' and n:
            contrasts.extend((a,b) for a in ('stage_veto','r12','both_rank','parallel','r13')
                             for b in estimates if b not in ('R42',a))
            contrasts.extend((a,'full') for a in estimates if a not in ('R42','full'))
            contrasts.extend([('identity_rank','graph_rank'),('graph_rank','rank_safe'),
                              ('graph_rank','graph_parallel'),('graph_parallel','no_risk'),
                              ('switch_value','switch_safe'),('prior_only','no_graph'),
                              ('no_graph','no_risk'),('full','open_value')])
            contrasts = list(dict.fromkeys(contrasts))
        if cfg.get('solver')=='shortlist' and n:
            contrasts.extend((a,b) for a in ('stage_veto','both_rank','parallel','local','history')
                             for b in estimates if b not in ('R42',a))
            contrasts.extend((a,'full') for a in estimates if a not in ('R42','full'))
            contrasts.extend([('pair2','pair3'),('pair2','pair5'),('pair2','pair_auto'),
                              ('pair_auto','local'),('isotropic','hetero'),('hetero','local'),
                              ('stable','full'),('history_hard','history'),
                              ('local','full_raw'),('full_raw','full')])
            contrasts = list(dict.fromkeys(contrasts))
        if cfg.get('solver')=='risk' and n:
            contrasts.extend(('parallel',b) for b in estimates if b not in ('R42','parallel'))
            contrasts.extend((a,'full') for a in estimates if a not in ('R42','full'))
            contrasts.extend([('membership','actionable'),('actionable','conditional_cohort'),
                              ('conditional_cohort','joint'),('joint','budget'),('joint','consensus')])
            contrasts = list(dict.fromkeys(contrasts))
        if cfg.get('solver')=='dual' and n:
            if cfg.get('continuous'):
                contrasts.extend((a,b) for a in ('r17a','smooth_dual','smooth_old')
                                 for b in estimates if b not in ('R42',a))
            contrasts.extend((a,b) for a in ('parallel','actionable','protect','r16','hybrid')
                             for b in estimates if b not in ('R42',a))
            contrasts.extend((a,'full') for a in estimates if a not in ('R42','full'))
            contrasts.extend([('uncertain','dual'),('pooled','dual'),('uncertain','weak'),
                              ('rank_only','hybrid'),('expected','uncertain')])
            contrasts = list(dict.fromkeys(contrasts))
        for a,b in contrasts:
            first, second = estimates[a], estimates[b]
            gain = (first!=y)&(second==y)
            harm = (first==y)&(second!=y)
            same_group = np.array_equal(first<6,second<6)
            if n and (a,b) in [('reference','memory'),('memory','session'),('local_stable','full')]:
                require(same_group, 'Rank-only comparison changed group')
            transitions.append(dict(pool=pool,rx=rx,k=k,n=n,control=a,arm=b,
                corrected=int(gain.sum()),lost=int(harm.sum()),changed=int((first!=second).sum()),
                old_corrected=int(gain[y<6].sum()),old_lost=int(harm[y<6].sum()),
                group_switched=int(((first<6)!=(second<6)).sum())))
            if cfg.get('solver') in ('decoupled','counter','gain','persistence','actions','shortlist','risk','dual'):
                da = (y<6)&(restricted[a]==y)&(first>=6)
                db = (y<6)&(restricted[b]==y)&(second>=6)
                transitions[-1].update(displaced_before=int(da.sum()),displaced_after=int(db.sum()),
                    recovered=int((da&(second==y)).sum()),evicted=int((db&(first==y)).sum()),
                    old_rank_changes=int(((y<6)&(restricted[a]!=restricted[b])).sum()),
                    new_corrected=int(gain[y>=6].sum()),new_lost=int(harm[y>=6].sum()))
                if cfg.get('solver') in ('gain','persistence','actions','shortlist','risk','dual'):
                    switch = (first<6)!=(second<6)
                    transitions[-1].update(switch_gain=int((switch&gain).sum()),
                        switch_harm=int((switch&harm).sum()),
                        switch_neither=int((switch&~gain&~harm).sum()),
                        rank_gain=int((~switch&gain).sum()),rank_harm=int((~switch&harm).sum()))
                    if cfg.get('solver') in ('risk','dual'):
                        if a!='R42':
                            require(np.array_equal(switch,first!=second),'Non-boundary correction')
                        continue
                    if cfg.get('solver')=='shortlist':
                        if a=='parallel' and b not in ('URP','guard','stage_veto','both_rank','r11','r12'):
                            require(same_group,'Shortlist changed decision group')
                        continue
                    if cfg.get('solver')=='actions':
                        if a=='stage_veto' and b in ('graph_rank','identity_rank','rank_safe'):
                            require(same_group,'Rank-only policy changed group')
                        if a=='parallel' and b=='graph_parallel':
                            require(same_group,'Fixed gate changed group')
                        if a=='stage_veto' and b in ('prior_only','switch_value','switch_safe',
                                                     'no_graph','no_risk','full','open_value'):
                            ceiling = 'r11' if b=='open_value' else 'parallel'
                            require(not np.any(switch&((first>=6)|(estimates[ceiling]<6))),
                                    'Policy moved outside its proposal set')
                        continue
                    if cfg.get('solver')=='persistence':
                        if a=='both_rank' and b not in ('guard','URP','stage_veto','r11','r12','rank_gate'):
                            require(np.array_equal(restricted[a],restricted[b])
                                    and np.array_equal(first!=second,switch)
                                    and not np.any(switch&((first>=6)|(estimates['r11']<6))),
                                    'Persistence changed ranks or exceeded proposal set')
                        if (a,b) in [('stage_veto','both_rank'),('rank_gate','parallel')]:
                            require(same_group,'Rank-only arm changed group')
                        continue
                    if a=='stage_veto' and b in ('hard_rank','new_rank','old_rank','both_rank'):
                        require(same_group,'Rank intervention moved group')
                    if a=='stage_veto' and b in ('vote','pair_veto','margin_gain','expect',
                                                  'credible','r11','switch_rank','full'):
                        require(np.array_equal(first!=second,switch)
                                and not np.any(switch&(first>=6))
                                and not np.any(switch&(estimates['r11']<6)),
                                'Non-proposal correction')
                    continue
                if cfg.get('solver')=='counter':
                    if a!='R42':
                        require(np.array_equal(restricted[a],restricted[b]) and
                                np.array_equal(first==second,(first<6)==(second<6)),
                                'Counter intervention changed within-group ranks')
                    continue
                if (a,b) in [('URP','full'),('URR','GRR'),('URW','GRW'),('URP','uniform'),
                             ('URP','uncapped')]:
                    require(not np.any((first<6)&(second>=6)) and not harm[y<6].any()
                            and not gain[y>=6].any(), 'One-sided correction invariant failed')
                if (a,b) in [('URP','UPP'),('URR','URP'),('URW','URP'),('GRR','full'),
                             ('GRW','full')] or (a!='R42' and len(a)==len(b)==3 and
                                                   a[0]==b[0] and a[0] in 'RWU'):
                    require(same_group, 'Rank-only comparison changed assignment')
    result = dict(rows=stats, changes=transitions, fits=fits, timings=read(current/'complete.json'))
    if history:
        result['retention'] = longitudinal(history,labels,pool,rx)
    if coverage:
        result['coverage'] = coverage
    if boundary:
        result['boundary'] = boundary
    if validity:
        result['validity'] = validity
    return result


def main(config):
    cfg = read(Path('configs')/config)
    root = Path.cwd().parents[1]/'runs'/cfg['run_id']
    rt = read(root.parents[1]/'releases'/(cfg['parent']+'-release')/'runtime.json')
    closed = read(root/'predictions_complete.json')
    require(closed['status']=='ALL_PREDICTIONS_FIXED' and not closed['G_loaded'] and
            closed['G_calls']==0 and not closed['query_fit'], 'Raw-only frozen predictions required')
    jobs = [(pool,rx) for pool,entries in cfg['pools'].items() for rx in entries]
    require(len(jobs)==closed['units'] and all(
        read(root/pool/rx/'scores/complete.json')['status']=='SCORED_COMPLETE' for pool,rx in jobs),
        'Finish the original scorer first')
    output = {pool+'-'+rx:dump_unit(cfg, rt, root, pool, rx) for pool,rx in jobs}
    sys.stdout.buffer.write(gzip.compress(json.dumps(output,allow_nan=False).encode('utf-8')))


if __name__ == '__main__':
    main(sys.argv[1])
