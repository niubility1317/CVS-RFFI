"""Truth-side only. Unit macro averages and physical paired transitions."""
import csv

import numpy as np

from .episodic_score import metrics
from .io import read, require, write
from .scalr_shared_run import context, bindings, task_dir, arms


def macro(y, pred, labels):
    return float(np.mean([(pred[y==j]==j).mean() for j in labels])*100)


def transitions(y, pred, past, group, cut):
    previous = group & (past == y)
    lost = previous & (pred != y)
    den = int(previous.sum())
    kept = int((previous & (pred == y)).sum())
    return dict(previous_correct=den, kept=kept, to_batch=int((lost & (pred >= cut)).sum()),
                other_loss=int((lost & (pred < cut)).sum()),
                recovered=int((group & (past != y) & (pred == y)).sum()),
                retention=100*kept/den if den else None)


def csv_file(root, name, records):
    with (root/name).open('x', encoding='utf-8', newline='') as file:
        out = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        out.writeheader()
        out.writerows(records)


def omit_each_tx(device,path,method='periodic'):
    # Sensitivity of the final macro summary, with all predictions held fixed.
    table = {(r['pool'],r['rx'],r['arm'],int(r['n']),r['tx']):r['recall'] for r in device
             if r['path']==path and r['arm'] in ('endorse',method) and r['n'] in (0,20)}
    groups = {}
    for pool,rx,arm,n,tx in table:
        if arm=='endorse':
            groups.setdefault((pool,rx),{0:set(),20:set()})[n].add(tx)
    classes = set.union(*(g[20] for g in groups.values()))
    result = {}
    for omit in sorted(classes):
        gain = []
        for (pool,rx),g in groups.items():
            old,new = g[0]-{omit},g[20]-g[0]-{omit}
            def h(arm):
                def mean(group):
                    return np.mean([table[pool,rx,arm,20,key] for key in sorted(group)])
                a,b = mean(old),mean(new)
                return 2*a*b/max(a+b,1e-12)
            gain.append(h(method)-h('endorse'))
        result[str(omit)] = float(np.mean(gain))
    return result


def distance_rows(stage,table,y,distances,kinds,primary='exchange'):
    """Evaluate known classes only after all unit predictions have been frozen."""
    ids = np.arange(len(y))
    classes = np.arange(distances.shape[2])
    for key,d in zip(kinds,distances,strict=True):
        require(np.isfinite(d).all() and d.shape==(len(y),len(classes)),'Distance coverage mismatch')
        pos = d[ids,y]
        wrong = np.where(classes[None,:]==y[:,None],np.inf,d)
        rival = wrong.argmin(1)
        neg = wrong[ids,rival]
        scaled = (neg-pos)/np.maximum(neg+pos,1e-10)
        win = table[primary]
        gap = np.where(classes[None,:]==win[:,None],np.inf,d).min(1)-d[ids,win]
        for j in classes:
            keep = y==j
            yield dict(stage,geometry=key,class_index=int(j),count=int(keep.sum()),
                       true_distance=float(pos[keep].mean()),impostor=float(neg[keep].mean()),
                       gap=float((neg-pos)[keep].mean()),relative_gap=float(scaled[keep].mean()),
                       q10=float(np.quantile(scaled[keep],.1)),
                       nearest=float((d.argmin(1)[keep]==j).mean()*100),
                       agreement=float((gap[keep]>0).mean()*100),
                       rival_old=float((rival[keep]<6).mean()*100))


def transfer_rows(stage,table,restricted,y):
    """Two-order attribution of the change G*Y. G is old-group admission and Y correct old rank."""
    contrasts = [('plain','plain_old','plain_joint'),('white','kernel_old','kernel_joint'),
                     ('R70','phase_old','rephase'),('R72','exchange_anchor','exchange'),
                     ('policy','rephase','exchange'),('competition','exchange_rank','exchange')]
    if 'concord' in table:
        contrasts.extend([('R74','concord_anchor','concord'),('main','rephase','concord'),
                          ('contest','concord_rank','concord'),('arrivals','rephase','concord_rank')])
    if 'prism' in table:
        contrasts.extend([('R76','prism_anchor','prism'),('branches','concord','prism'),
                          ('direct','concord','prism_native'),('agreement','prism_native','prism')])
    if 'renew' in table:
        contrasts.extend([('R78','renew_anchor','renew'),('renewal','concord','renew'),
                          ('prior','concord','renew_old'),('pamf','renew_old','renew_rank'),
                          ('strength','renew_rank','renew'),('gate_only','concord','renew_gate')])
    if 'accord' in table:
        contrasts.extend([('R80','accord_anchor','accord'),('verified','concord','accord'),
                          ('alternative','accord_guard','accord'),('nominate','accord_new','accord'),
                          ('geometry','accord_pair','accord')])
    if 'reconcile' in table:
        contrasts.extend([('R82','reconcile_anchor','reconcile'),('risk','accord','reconcile'),
                          ('protect','accord','reconcile_rank'),('credit','reconcile_rank','reconcile_credit'),
                          ('reuse','reconcile_credit','reconcile'),('residual','reconcile_delta','reconcile')])
    if 'contrast' in table:
        contrasts.extend([('R84','contrast_anchor','contrast'),('residual_pair','reconcile','contrast'),
                          ('fallback','reconcile','contrast_rank'),('displace','contrast_rank','contrast'),
                          ('pa','contrast_mean','contrast'),('refine','contrast_gate','contrast')])
    if 'align' in table:
        contrasts.extend([('R86','align_anchor','align'),('alignment','reconcile','align'),
                          ('rerank','reconcile','align_rank'),('arbitrate','align_rank','align'),
                          ('symmetric','align_guard','align'),('intragroup','align_gate','align')])
    if 'neighbor' in table:
        contrasts.extend([('R88','neighbor_anchor','neighbor'),('retrieval','align','neighbor'),
                          ('local_rank','align','neighbor_rank'),('local_gate','neighbor_rank','neighbor'),
                          ('phase_guard','neighbor_free','neighbor'),('shared_local','neighbor_static','neighbor'),
                          ('local_extra','neighbor_gate','neighbor')])
    if 'revisit' in table:
        contrasts.extend([('R90','revisit_anchor','revisit'),('revision90','neighbor','revisit'),
                          ('incoming','neighbor','revisit_current'),('past','revisit_current','revisit'),
                          ('narrow','revisit_broad','revisit'),('condition','revisit_direct','revisit'),
                          ('present','revisit_history','revisit')])
    for name,a,b in contrasts:
        ga,gb = (table[k]<6 for k in (a,b))
        ya,yb = (restricted[k]==y for k in (a,b))
        def rate(v):
            return float(100*np.mean([v[y==j].mean() for j in range(6)]))
        rank = .5*rate((yb.astype(float)-ya)*(ga.astype(float)+gb))
        gate = .5*rate((gb.astype(float)-ga)*(ya.astype(float)+yb))
        net = rate((gb&yb).astype(float)-(ga&ya))
        require(abs(rank+gate-net)<1e-8,'Attribution does not conserve old recall')
        require(all(np.array_equal((table[k]==y)&(y<6),(table[k]<6)&(restricted[k]==y)&(y<6))
                    for k in (a,b)),'Inconsistent old-class restriction')
        yield dict(stage,contrast=name,before=a,after=b,rank=rank,gate=gate,net=net,
                   restricted=rate(yb.astype(float)-ya),
                   lost_repair=rate((~ya)&yb&(~gb)),saved_repair=rate((~ya)&yb&gb),
                   old_to_new=rate(ga&~gb),new_to_old=rate(gb&~ga))


def cohort_rows(stage,table,y,cut):
    """Class-balanced destinations including within-group mistakes, conditioned on truth."""
    arms=('rephase','exchange','concord_rank','concord_anchor','concord_direct','concord_pool','concord')
    if 'prism' in table:
        arms+=('prism','prism_anchor','prism_native','prism_union','prism_raw')
    if 'renew' in table:
        arms+=('renew','renew_anchor','renew_old','renew_rank','renew_gate','renew_off')
    if 'accord' in table:
        arms+=('accord','accord_anchor','accord_guard','accord_new','accord_pair','accord_off')
    if 'reconcile' in table:
        arms+=('reconcile','reconcile_anchor','reconcile_rank','reconcile_credit','reconcile_delta','reconcile_off')
    if 'contrast' in table:
        arms+=('contrast','contrast_anchor','contrast_rank','contrast_gate','contrast_mean','contrast_off')
    if 'align' in table:
        arms+=('align','align_anchor','align_rank','align_gate','align_guard','align_off')
    if 'neighbor' in table:
        arms+=('neighbor','neighbor_anchor','neighbor_rank','neighbor_gate','neighbor_static','neighbor_free','neighbor_off')
    if 'revisit' in table:
        arms+=('revisit','revisit_anchor','revisit_current','revisit_history','revisit_direct','revisit_broad','revisit_off')
    for arm in arms:
        pred=table[arm]
        for j in range(6+stage['n']):
            group='original' if j<6 else 'previous' if j<cut else 'arriving'
            v=pred[y==j]
            yield dict(stage,arm=arm,group=group,class_index=j,count=len(v),correct=int((v==j).sum()),
                       to_original=int(((v!=j)&(v<6)).sum()),
                       to_previous=int(((v!=j)&(v>=6)&(v<cut)).sum()),
                       to_arriving=int(((v!=j)&(v>=cut)).sum()))


def score(config):
    cfg, rt, root = context(config)
    require(read(root/'predictions_complete.json')['status']=='ALL_PREDICTIONS_FIXED', 'Incomplete launch')
    cold = cfg.get('solver')=='cold'
    confirm = cfg.get('solver') in ('revisit','fresh_revisit','neighbor','fresh_neighbor','align','fresh_align','contrast','fresh_contrast','reconcile','fresh_reconcile','accord','fresh_accord','renew','fresh_renew','prism','fresh_prism','concord','fresh_concord','exchange','fresh_exchange','rephase','fresh_rephase','quorum','fresh_quorum','revision','replay_revision','confirm_revision','fresh_revision','periodic','replay_periodic','confirm_periodic','fresh_periodic','endorse','replay_endorse','confirm_endorse','coherent','replay_coherent','confirm_coherent','cycle','confirm_cycle','witness','confirm_witness','subband','confirm_subband','confirm_pressure','confirm_wave','confirm_prefix','confirm_quantile','confirm_survival','confirm_relative','confirm_modulate','confirm_spectral','confirm_guard')
    out = root/'results'
    out.mkdir(exist_ok=False)
    repairs,geometry,attribution,flows = [],[],[],[]
    details, groups, pairs, costs, slices, device, shared = [], [], [], [], [], [], []
    for path in cfg['paths']:
        for u in cfg['units']:
            cap, _ = bindings(cfg, rt, u)
            d = task_dir(root, path, u)
            done = read(d/'complete.json')
            ident = dict(path=path, pool=u['pool'], episode=u['episode'], rx=u['rx'], seed=cfg['seed'])
            for fit in read(d/'fits.json'):
                costs.append(dict(**ident, **fit, query_feature_s=done['feature_s'],
                                  decision_s=done['decision_s'], peak_bytes=done['peak_bytes']))
            truth = cap.parents[3]/'score_only'/u['pool']/u['episode']/(u['rx']+'.npz')
            with np.load(truth, allow_pickle=False) as z:
                labels, scenes, days = (z[k] for k in ('labels','scene_indices','days'))
            prev, baseline, peaks = {}, {}, {}
            cut = 6
            for row in done['rows']:
                n = row['n']
                spec = read(cap/'splits'/(row['split_id']+'.json'))
                names = spec['registered_classes']
                table, restricted, hit = {}, {}, {}
                indices = None
                for arm, file in row['files'].items():
                    with np.load(file, allow_pickle=False) as z:
                        q = z['query_indices']
                        if cfg['primary'] in ('rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
                            require(indices is None or np.array_equal(q,indices),'Reference query index order mismatch')
                            indices = q
                        if arm==cfg['primary'] and arm in ('revisit','neighbor','align','contrast','reconcile','accord','renew','prism','concord','exchange'):
                            distances,kinds=z['distances'],z['kinds'].tolist()
                        if arm=='concord' and cfg['primary'] in ('prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
                            guard_distance=z['distances'][z['kinds'].tolist().index('combined')]
                        if arm=='exchange' and cfg['primary'] in ('revisit','neighbor','align','contrast','reconcile','accord','renew','prism','concord'):
                            previous_distance=z['distances'][z['kinds'].tolist().index('combined')]
                        table[arm] = z['predicted_indices']
                        if n:
                            restricted[arm] = z['old_restricted_indices']
                        if 'top5' in z:
                            hit[arm] = (z['top5'] == labels[q,None])
                y = labels[q]
                require(set(np.unique(y))==set(range(6+n)), 'Incorrect query membership')
                if n:
                    loc = np.full(len(labels), -1, int)
                    loc[q] = np.arange(len(q))
                    take = loc[previous_q]
                    require((take>=0).all() and (y[take]<cut).all() and int((y<cut).sum())==len(take),
                            'Inconsistent common query')
                stage = dict(ident, n=n)
                if cfg['primary'] in ('exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
                    if cfg['primary'] in ('revisit','neighbor','align','contrast','reconcile','accord','renew','prism'):
                        distances=np.concatenate((distances,guard_distance[None]),axis=0)
                        kinds.append('R74')
                        if not n:
                            require(np.array_equal(table[cfg['primary']],table['rephase']) and
                                    np.array_equal(table[cfg['primary']+'_start'],table['phase_start']),'Initial scores mismatch')
                    if cfg['primary'] in ('concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
                        distances=np.concatenate((distances,previous_distance[None]),axis=0)
                        kinds.append('R72')
                        if n:
                            flows.extend(cohort_rows(stage,table,y,cut))
                        else:
                            require(np.array_equal(table['concord'],table['rephase']) and
                                    np.array_equal(table['concord_start'],table['phase_start']),'Concord B mismatch')
                    geometry.extend(distance_rows(stage,table,y,distances,kinds,cfg['primary']))
                    if n:
                        attribution.extend(transfer_rows(stage,table,restricted,y))
                    else:
                        require(np.array_equal(table['exchange'],table['rephase']) and
                                np.array_equal(table['exchange_start'],table['phase_start']),'Mismatched starting point')
                if cfg['primary'] in ('rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
                    if not n:
                        origin = q.copy()
                        start = {key:table[key].copy() for key in ('revision','phase_start')}
                        require(np.array_equal(table['revision'],table['rephase']),'Changed R64 starting point')
                    else:
                        take0 = loc[origin]
                        require((take0>=0).all() and (y[take0]<6).all()
                                and int((y<6).sum())==len(take0),'Different six-class cohort')
                        truth0 = y[take0]
                        arms_to_check = ('rephase','phase_off','phase_old','revision')
                        if cfg['primary']=='revisit':
                            arms_to_check += ('revisit','revisit_current','revisit_history','revisit_direct','revisit_broad','revisit_anchor','revisit_off')
                        if cfg['primary'] in ('neighbor','revisit'):
                            arms_to_check += ('neighbor','neighbor_rank','neighbor_gate','neighbor_static','neighbor_free','neighbor_anchor','neighbor_off')
                        if cfg['primary'] in ('align','neighbor','revisit'):
                            arms_to_check += ('align','align_rank','align_gate','align_guard','align_anchor','align_off')
                        if cfg['primary']=='contrast':
                            arms_to_check += ('contrast','contrast_rank','contrast_gate','contrast_mean','contrast_anchor','contrast_off')
                        if cfg['primary'] in ('reconcile','contrast','align','neighbor','revisit'):
                            arms_to_check += ('reconcile','reconcile_rank','reconcile_credit','reconcile_delta','reconcile_anchor','reconcile_off')
                        if cfg['primary'] in ('accord','reconcile','contrast','align','neighbor','revisit'):
                            arms_to_check += ('accord','accord_guard','accord_new','accord_pair','accord_anchor','accord_off')
                        if cfg['primary']=='renew':
                            arms_to_check += ('renew','renew_old','renew_rank','renew_gate','renew_anchor','renew_off')
                        if cfg['primary']=='prism':
                            arms_to_check += ('prism','prism_native','prism_raw','prism_union','prism_anchor','prism_off')
                        if cfg['primary'] in ('concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
                            arms_to_check += ('concord','concord_rank','concord_anchor','concord_off','concord_pool')
                        if cfg['primary'] in ('exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
                            arms_to_check += ('exchange','exchange_off','exchange_anchor','exchange_rank','blend')
                        for arm in arms_to_check:
                            for key,base in start.items():
                                for target,values in [('R',restricted[arm]),('C',table[arm])]:
                                    new_pred = values[take0]
                                    before,after = base==truth0,new_pred==truth0
                                    repaired = (~before)&after
                                    hurt = before&~after
                                    repairs.append(dict(stage,arm=arm,origin=key,target=target,
                                        count=len(base),fixed=int(repaired.sum()),broken=int(hurt.sum()),
                                        kept=int((before&after).sum()),net=int(after.sum()-before.sum()),
                                        to_new=int((before&(new_pred>=6)).sum()),
                                        wrong_old=int((hurt&(new_pred<6)).sum())))
                for arm, pred in table.items():
                    record = dict(stage, arm=arm)
                    m = metrics(y, pred, len(names))
                    old = 100*m['old_macro_accuracy']
                    if not n:
                        baseline[arm] = old
                    r = macro(y, restricted[arm], range(6)) if n else old
                    stats = dict(count=len(q), correct=m['correct'], old=old, B=baseline[arm], R=r,
                                 internal=baseline[arm]-r, displacement=r-old, loss=baseline[arm]-old,
                                 f1=100*m['macro_f1'], floor=100*m['class_floor'])
                    if n:
                        stats.update(new=100*m['new_macro_accuracy'], H=100*m['H_macro'],
                                     added=macro(y,pred,range(cut,6+n)))
                        if cut>6:
                            stats['historical'] = macro(y,pred,range(6,cut))
                        for key, group in [('old',y[take]<6),('historical',y[take]>=6)]:
                            if group.any():
                                nums = transitions(y[take], pred[take], prev[arm], group, cut)
                                groups.append(dict(record, group=key, **nums))
                                stats[key+'_retention'] = nums['retention']
                    if arm in hit:
                        for k in (2, 5):
                            stats['top'+str(k)] = float(hit[arm][:, :k].any(1).mean()*100)
                    details.append(dict(record, **stats))
                    for j, (recall, count) in enumerate(zip(m['class_recall'],m['class_counts'])):
                        peak = max(peaks.get((arm,j), 0.), recall)
                        peaks[arm,j] = peak
                        device.append(dict(record, tx=names[j], count=count, recall=recall*100,
                                           forgetting=(peak-recall)*100))
                    for key, axis in [('scene',scenes),('day',days)]:
                        for val in np.unique(axis[q]):
                            mask = axis[q]==val
                            sm = metrics(y[mask], pred[mask], len(names))
                            slices.append(dict(record, axis=key, value=int(val), count=sm['count'],
                                **{j:sm[j]*100 if sm[j] is not None else None for j in
                                   ('old_macro_accuracy','new_macro_accuracy','H_macro','macro_f1')}))
                    for ref in (('identity','joint') if cold else ('R42','parallel','endorse','periodic','revision','rephase','exchange','concord','accord','reconcile','align','neighbor','revisit_anchor')
                                if cfg['primary']=='revisit' else ('R42','parallel','endorse','periodic','revision','rephase','exchange','concord','accord','reconcile','align','neighbor_anchor')
                                if cfg['primary']=='neighbor' else ('R42','parallel','endorse','periodic','revision','rephase','exchange','concord','accord','reconcile',cfg['primary']+'_anchor')
                                if cfg['primary'] in ('contrast','align') else ('R42','parallel','endorse','periodic','revision','rephase','exchange','concord','accord','reconcile_anchor')
                                if cfg['primary']=='reconcile' else ('R42','parallel','endorse','periodic','revision','rephase','exchange','concord','accord_anchor')
                                if cfg['primary']=='accord' else ('R42','parallel','endorse','periodic','revision','rephase','exchange','concord','renew_anchor')
                                if cfg['primary']=='renew' else ('R42','parallel','endorse','periodic','revision','rephase','exchange','concord','prism_anchor')
                                if cfg['primary']=='prism' else ('R42','parallel','endorse','periodic','revision','rephase','exchange','concord_anchor')
                                if cfg['primary']=='concord' else ('R42','parallel','endorse','periodic','revision','rephase','exchange_anchor')
                                if cfg['primary']=='exchange' else ('R42','parallel','endorse','periodic','revision')
                                if cfg['primary'] in ('quorum','rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit') else ('R42','parallel','endorse','periodic')
                                if cfg['primary']=='revision' else ('R42','parallel','endorse','coherent')
                                if cfg['primary']=='periodic' else ('R42','parallel','cycle','coherent')
                                if cfg['primary']=='endorse' else ('R42','parallel','cycle','band_free')
                                if cfg['primary']=='coherent' else ('R42','parallel','band_free','subband')
                                if cfg.get('solver') in ('cycle','confirm_cycle','witness','confirm_witness') else ('R42','parallel','spectral')
                                if cfg.get('solver') in ('subband','confirm_subband') else ('R42','parallel','prefix','spectral')
                                if cfg.get('solver') in ('guard','confirm_guard') else ('R42','parallel','prefix','modulate')
                                if cfg.get('solver') in ('spectral','confirm_spectral') else ('R42','parallel','prefix','relative')
                                if cfg.get('solver') in ('modulate','confirm_modulate') else ('R42','parallel','prefix','wave')
                                if cfg.get('solver')=='confirm_relative' else ('R42','parallel','prefix','survival')
                                if cfg.get('solver')=='relative' else ('R42','parallel','prefix','quantile')
                                if cfg.get('solver') in ('survival','confirm_survival') else ('R42','parallel','wave','prefix')
                                if cfg.get('solver')=='confirm_quantile' else ('R42','parallel','pressure','wave')
                                if cfg.get('solver')=='confirm_prefix' else ('R42','parallel','pressure','wave_old')
                                if cfg.get('solver')=='confirm_wave' else ('R42','parallel') if confirm
                                else ('R42','parallel','wave','prefix') if cfg.get('solver')=='quantile'
                                else ('R42','parallel','wave','frontier') if cfg.get('solver')=='prefix'
                                else ('R42','parallel','wave','pressure') if cfg.get('solver')=='frontier'
                                else ('R42','parallel','pressure','wave_old') if cfg.get('solver')=='wave'
                                else ('R42','parallel','identity','old','joint')):
                        right = table[ref] == y
                        for key, group in [('old',y<6), ('historical',(y>=6)&(y<cut)), ('added',y>=cut)]:
                            if group.any():
                                wins = int((group & ~right & (pred==y)).sum())
                                losses = int((group & right & (pred!=y)).sum())
                                pairs.append(dict(record, ref=ref, group=key, count=int(group.sum()),
                                             wins=wins, losses=losses, net=wins-losses,
                                             changed=int((group & (pred!=table[ref])).sum())))
                for fold in range(0 if cold else 2):
                    which = list(range(fold, 6, 2))
                    prefix = ('adapt_' if cfg['primary'] in ('rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit') else 'period_' if cfg['primary'] in ('periodic','revision','quorum','rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit') else
                              'co_' if cfg['primary'] in ('endorse','coherent') else
                              'lag_' if cfg.get('solver') in ('cycle','confirm_cycle') else
                              'w_' if cfg.get('solver') in ('witness','confirm_witness') else
                              'band_' if cfg.get('solver') in ('subband','confirm_subband') else
                              'spec_' if cfg.get('solver') in ('spectral','confirm_spectral','guard','confirm_guard') else
                              'wave_' if cfg.get('solver') in ('wave','confirm_wave','frontier','prefix','confirm_prefix','quantile','confirm_quantile','survival','confirm_survival','relative','confirm_relative','modulate','confirm_modulate') else
                              'layer_' if cfg.get('solver') in ('local','cohort','resample','admission','pressure','quality','confirm_pressure') else
                              'protect_' if 'previous_predictions' in cfg else '')
                    a, b = table[f'{prefix}old{fold}'], table[f'{prefix}joint{fold}']
                    shared.append(dict(stage, fold=fold, identities=[names[i] for i in which],
                        held_old=macro(y,a,which), held_joint=macro(y,b,which),
                        delta=macro(y,b,which)-macro(y,a,which),
                        added_delta=macro(y,b,range(cut,6+n))-macro(y,a,range(cut,6+n)) if n else None))
                    if cfg['primary'] in ('neighbor','revisit'):
                        old_fit,pooled_fit=table[f'near_old{fold}'],table[f'near_joint{fold}']
                        left,right=macro(y,old_fit,which),macro(y,pooled_fit,which)
                        shared[-1].update(local_old=left,local_joint=right,local_delta=right-left,
                            local_added=macro(y,pooled_fit,range(cut,6+n))-macro(y,old_fit,range(cut,6+n)) if n else None)
                    if cfg['primary']=='revisit':
                        old_fit,pooled_fit=table[f'tight_old{fold}'],table[f'tight_joint{fold}']
                        left,right=macro(y,old_fit,which),macro(y,pooled_fit,which)
                        shared[-1].update(tight_old=left,tight_joint=right,tight_delta=right-left,
                            tight_added=macro(y,pooled_fit,range(cut,6+n))-macro(y,old_fit,range(cut,6+n)) if n else None)
                previous_q, prev, cut = q, table, 6+n
    for name, data in [('cohorts',flows),('geometry',geometry),('attribution',attribution),('old_repair',repairs),('units',details), ('retention',groups), ('paired',pairs), ('costs',costs),
                       ('devices',device), ('slices',slices), ('heldout',shared)]:
        if data:
            csv_file(out, name+'.csv', data)
    summary, verdict = [], {}
    for path in cfg['paths']:
        matrix = {}
        for n in cfg['sessions']:
            for arm in (*arms(cfg), *(['A0'] if not n else [])):
                rows = [r for r in details if r['path']==path and r['n']==n and r['arm']==arm]
                require(len(rows)==len(cfg['units']), 'Missing score')
                avg = {k:float(np.mean([r[k] for r in rows if r[k] is not None]))
                       for k in rows[0] if k not in ('path','episode','pool','rx','seed','n','arm')
                       and any(r[k] is not None for r in rows)}
                matrix[n,arm] = avg
                summary.append(dict(path=path,n=n,arm=arm,units=len(rows),**avg))
        a = cfg['primary']
        last = matrix[20,a]
        if cold:
            ref = matrix[20,'identity']
            delta = last['H']-ref['H']
            gain_old = last['old']-ref['old']
            gain_batch = last['added']-ref['added']
            verdict[path] = dict(scope='C0', H=last['H'], delta=delta, old_delta=gain_old,
                                 batch_delta=gain_batch, loss=last['loss'],
                                 cold_pass=bool(delta>0 and gain_old>=0 and gain_batch>=-.5))
            continue
        gain = last['H'] - matrix[20,'R42']['H']
        diff = last['H'] - matrix[20,'parallel']['H']
        batch = [matrix[n,a]['added']-matrix[n,'parallel']['added'] for n in cfg['sessions'][1:]]
        old = [matrix[n,a]['old_retention'] for n in cfg['sessions'][1:]]
        hist = [matrix[n,a]['historical_retention'] for n in cfg['sessions'][2:]]
        folds = [v for v in shared if v['path']==path and v['n']==20]
        verdict[path] = dict(H=last['H'], gain42=gain, gain13=diff, batch=batch, loss=last['loss'],
                             old=old, historical=hist, heldout=float(np.mean([v['delta'] for v in folds])),
                             heldout_batch=float(np.mean([v['added_delta'] for v in folds])),
                             P0=bool(gain>=1 and diff>0 and min(batch)>=-.5 and last['loss']<=8
                                     and min(old)>=95 and min(hist)>=90))
        if cfg['primary'] in ('periodic','revision','quorum','rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
            delta = {key:last[key]-matrix[20,'endorse'][key] for key in
                     ('B','old','new','H','added','historical','f1','floor','loss')}
            sensitivity = omit_each_tx(device,path,cfg['primary'])
            worst = min(sensitivity.values())
            verdict[path].update(delta57=delta,omitted_h=sensitivity,
                strict=bool(delta['H']>0 and min(delta['old'],delta['new'])>=0 and last['loss']<=5 and worst>0),
                extend=bool(verdict[path]['P0'] and delta['old']>0 and delta['H']>0 and delta['new']>=-.5))
            if cfg['primary'] in ('revision','quorum','rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
                against = {key:last[key]-matrix[20,'periodic'][key] for key in delta}
                verdict[path].update(delta60=against,extend=verdict[path]['extend'] and bool(against['loss']<0))
            if cfg['primary']=='quorum':
                prev = {key:last[key]-matrix[20,'revision'][key] for key in delta}
                verdict[path].update(delta64=prev,extend=bool(verdict[path]['P0'] and verdict[path]['strict']
                                     and prev['loss']<0 and prev['new']>=-.5))
            if cfg['primary']=='rephase':
                prev = {key:last[key]-matrix[20,'revision'][key] for key in delta}
                effect = {key:last[key]-matrix[20,'phase_old'][key] for key in delta}
                early = matrix[20,'phase_start']
                v = verdict[path]
                v.update(delta64=prev,shared_delta=effect,early_loss=early['loss'],
                         negative=bool(last['loss']<0),negative_early=bool(early['loss']<0),
                         transfer_pass=bool(v['heldout']>=1 and v['heldout_batch']>=-.5),
                         extend=bool(v['P0'] and last['internal']<0 and prev['old']>0
                                     and prev['H']>0 and prev['new']>=-.5))
            if cfg['primary']=='exchange':
                def difference(key):
                    return {m:last[m]-matrix[20,key][m] for m in delta}
                d70 = difference('rephase')
                v = verdict[path]
                v.update(delta64=difference('revision'),delta70=d70,shared_delta=difference('exchange_anchor'),
                         early_loss=matrix[20,'exchange_start']['loss'],negative=bool(last['loss']<0),
                         negative_early=bool(matrix[20,'exchange_start']['loss']<0),
                         transfer_pass=bool(v['heldout']>=1 and v['heldout_batch']>=-.5),
                         extend=bool(v['P0'] and last['internal']<0 and d70['H']>=-.15
                                     and max(d70['old'],d70['new'])>0 and min(d70['old'],d70['new'])>=-.2))
            if cfg['primary'] in ('concord','prism','renew','accord','reconcile','contrast','align','neighbor','revisit'):
                def change(key):
                    return {m:last[m]-matrix[20,key][m] for m in delta}
                def nearest(key):
                    return float(np.mean([r['nearest'] for r in geometry if r['path']==path
                                          and r['n']==20 and r['geometry']==key]))
                v=verdict[path]
                d70=change('rephase')
                separation=nearest('combined')-nearest('R72')
                early=matrix[20,cfg['primary']+'_start']['loss']
                v.update(delta64=change('revision'),delta70=d70,delta72=change('exchange'),
                         shared_delta=change(cfg['primary']+'_anchor'),early_loss=early,
                         nearest_delta72=separation,negative=bool(last['loss']<0),
                         negative_early=bool(early<0),
                         transfer_pass=bool(v['heldout']>=1 and v['heldout_batch']>=-.5),
                         extend=bool(v['P0'] and separation>0 and min(d70[k] for k in ('old','new','H'))>=-.10))
                if cfg['primary'] in ('renew','accord','reconcile','contrast','align','neighbor','revisit'):
                    d74=change('concord')
                    v.update(delta74=d74,nearest_delta74=nearest('combined')-nearest('R74'),
                             nearest_native=nearest('native'),
                             extend=bool(v['P0'] and d74['H']>0 and d74['old']>0 and
                                         (d74['new']>0 if cfg['primary']=='accord' else d74['new']>=-.10)))
                if cfg['primary']=='reconcile':
                    d80=change('accord')
                    first_gain=matrix[5,'reconcile']['old_retention']-matrix[5,'accord']['old_retention']
                    v.update(delta80=d80,first_gain80=first_gain,
                             extend=bool(v['P0'] and first_gain>0 and
                                         min(d80[t] for t in ('old','new','H'))>=-.10 and
                                         max(d80['old'],d80['new'])>0))
                if cfg['primary'] in ('contrast','align','neighbor','revisit'):
                    d82=change('reconcile')
                    v.update(delta80=change('accord'),delta82=d82,
                             first_gain82=matrix[5,cfg['primary']]['old_retention']-matrix[5,'reconcile']['old_retention'],
                             simplex_delta=nearest('simplex')-nearest('combined'),
                             extend=bool(v['P0'] and min(d82[t] for t in ('old','new','H'))>=-.10))
                if cfg['primary'] in ('neighbor','revisit'):
                    d86=change('align')
                    local=[r for r in shared if r['path']==path and r['n']==20]
                    v.update(delta86=d86,first_gain86=matrix[5,cfg['primary']]['old_retention']-matrix[5,'align']['old_retention'],
                             local_heldout=float(np.mean([r['local_delta'] for r in local])),
                             local_added=float(np.mean([r['local_added'] for r in local])),
                             nearest_local=nearest('joint_neighbor'),
                             extend=bool(v['P0'] and min(d86[t] for t in ('old','new','H'))>=-.10))
                if cfg['primary']=='revisit':
                    v.update(delta88=change('neighbor'),first_gain88=matrix[5,'revisit']['old_retention']-matrix[5,'neighbor']['old_retention'],
                             tight_heldout=float(np.mean([r['tight_delta'] for r in local])),
                             tight_added=float(np.mean([r['tight_added'] for r in local])),
                             extend=bool(v['P0'] and min(d86[t] for t in ('old','new','H','historical'))>=-.10))
                if cfg['primary']=='prism':
                    d74=change('concord')
                    sep=nearest('combined')-nearest('R74')
                    v.update(delta74=d74,nearest_delta74=sep,
                             nearest_vs_signal=nearest('combined')-nearest('without_pamf'),
                             extend=bool(v['P0'] and sep>0 and min(d74[k] for k in ('old','new','H'))>=-.10))
        if cfg['primary'] in ('endorse','coherent'):
            baseline = matrix[20,'cycle']
            gains = {key:last[key]-baseline[key] for key in ('H','old','new','f1','floor','added','historical','loss')}
            verdict[path].update(delta52=gains,strict=bool(last['loss']<=5 and gains['new']>=0),
                extend=bool(verdict[path]['P0'] and gains['loss']<0 and gains['H']>0 and gains['new']>=-.5))
            if cfg['primary']=='endorse':
                delta = {key:last[key]-matrix[20,'coherent'][key] for key in gains}
                verdict[path].update(delta54=delta,extend=bool(verdict[path]['P0'] and verdict[path]['strict']
                                                             and delta['loss']<0 and gains['H']>0))
        if cfg.get('solver') in ('cycle','confirm_cycle','witness','confirm_witness'):
            baseline = matrix[20,'band_free']
            gains = {key:last[key]-baseline[key] for key in ('H','old','new','f1','floor','added','historical','loss')}
            verdict[path].update(delta_free=gains,
                extend=bool(verdict[path]['P0'] and gains['loss']<0 and gains['new']>=-.5
                            and (cfg['primary']!='cycle' or gains['H']>0)))
        if cfg.get('solver') in ('subband','confirm_subband'):
            baseline = matrix[20,'spectral']
            gains = {key:last[key]-baseline[key] for key in ('H','old','new','f1','floor','added','historical','loss')}
            verdict[path].update(gain43=gains['H'],delta43=gains,
                extend=bool(verdict[path]['P0'] and gains['H']>0 and min(gains['old'],gains['new'])>=0
                            and gains['loss']<=0))
        if cfg.get('solver') in ('guard','confirm_guard'):
            verdict[path].update(gain43=last['H']-matrix[20,'spectral']['H'],
                                 extend=bool(verdict[path]['P0'] and last['loss']<=5))
        if cfg.get('solver') in ('spectral','confirm_spectral','modulate','confirm_modulate'):
            verdict[path].update(gain31=last['H']-matrix[20,'prefix']['H'],extend=verdict[path]['P0'])
        if cfg.get('solver') in ('relative','confirm_relative'):
            verdict[path].update(gain31=last['H']-matrix[20,'prefix']['H'],extend=verdict[path]['P0'])
        if cfg.get('solver') in ('survival','confirm_survival'):
            verdict[path].update(gain34=last['H']-matrix[20,'quantile']['H'],extend=verdict[path]['P0'])
        if cfg.get('solver') in ('quantile','confirm_quantile'):
            verdict[path].update(gain31=last['H']-matrix[20,'prefix']['H'],extend=verdict[path]['P0'])
        if cfg.get('solver')=='prefix':
            verdict[path].update(gain30=last['H']-matrix[20,'frontier']['H'],extend=verdict[path]['P0'])
        if cfg.get('solver')=='frontier':
            verdict[path].update(gain28=last['H']-matrix[20,'wave']['H'],extend=verdict[path]['P0'])
        if cfg.get('solver')=='confirm_prefix':
            verdict[path]['gain28'] = last['H']-matrix[20,'wave']['H']
        if cfg.get('solver')=='confirm_wave':
            verdict[path]['gain25'] = last['H']-matrix[20,'pressure']['H']
        if cfg.get('solver') in ('quality','wave'):
            delta = last['H'] - matrix[20,'pressure']['H']
            verdict[path].update(gain25=delta,extend=bool(verdict[path]['P0'] and delta>0))
    csv_file(out, 'summary.csv', summary)
    write(out/'verdict.json', verdict)
