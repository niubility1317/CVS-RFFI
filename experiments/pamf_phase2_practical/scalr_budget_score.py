"""Independent truth-side K/N and order diagnostics. Never imported by registration."""
from collections import defaultdict

import numpy as np

from .episodic_score import metrics
from .io import read, require, write
from .scalr_budget_run import check, folder
from .scalr_shared_run import bindings, context
from .scalr_shared_score import macro, transitions, csv_file


def score(config):
    cfg,rt,root = context(config)
    check(cfg)
    require(read(root/'predictions_complete.json')['status']=='ALL_PREDICTIONS_FIXED','Unfrozen predictions')
    out = root/'results'
    out.mkdir(exist_ok=False)
    units,groups,devices,costs,pairs,slices = [],[],[],[],[],[]
    for u in cfg['units']:
        cap,_ = bindings(cfg,rt,u)
        d = folder(root,u)
        done = read(d/'complete.json')
        ident = dict(path='S0Q0',pool=u['pool'],episode=u['episode'],rx=u['rx'],seed=cfg['seed'],k=u['k'])
        for item in read(d/'fits.json'):
            times = next(r['seconds'] for r in done['rows'] if r['n']==item['n'])
            costs.append(dict(**ident,**item,decision_s=times.get(item['order']),**{name:done[name] for name in
                ('feature_s','median_ms','p95_ms','reload_s','peak_bytes') if name!='feature_s'},
                query_feature_s=done['feature_s']))
        truth = cap.parents[3]/'score_only'/u['pool']/u['episode']/(u['rx']+'.npz')
        with np.load(truth,allow_pickle=False) as a:
            labels,scenes,days = (a[v] for v in ('labels','scene_indices','days'))
        past,peaks,arrived,initial = {},{},{},{}
        cut = 6
        for row in done['rows']:
            n = row['n']
            spec = read(cap/'splits'/(row['split_id']+'.json'))
            names = spec['registered_classes']
            table,old,hit = {},{},{}
            for arm,file in row['files'].items():
                with np.load(file,allow_pickle=False) as z:
                    q = z['query_indices']
                    table[arm] = z['predicted_indices']
                    old[arm] = z['old_restricted_indices'] if n else table[arm]
                    if 'top5' in z:
                        hit[arm] = z['top5']==labels[q,None]
            y = labels[q]
            require(set(np.unique(y))==set(range(6+n)),'Class coverage')
            if n:
                position = np.full(len(labels),-1,np.int64)
                position[q] = np.arange(len(q))
                take = position[last]
                require((take>=0).all() and (y[take]<cut).all() and int((y<cut).sum())==len(take),
                        'Previous query not preserved')
            for arm,pred in table.items():
                rowid = dict(ident,n=n,arm=arm)
                terminal = arm in ('reverse','published')
                m = metrics(y,pred,len(names))
                recall = 100*m['old_macro_accuracy']
                if not n:
                    initial[arm] = recall
                b = initial['forward' if terminal else arm]
                restricted = macro(y,old[arm],range(6))
                values = dict(count=len(q),correct=m['correct'],old=recall,B=b,R=restricted,loss=b-recall,
                              internal=b-restricted,displacement=restricted-recall,f1=100*m['macro_f1'],
                              floor=100*m['class_floor'])
                if n:
                    values.update(new=100*m['new_macro_accuracy'],H=100*m['H_macro'])
                    if not terminal:
                        values['added'] = macro(y,pred,range(cut,6+n))
                        if cut>6:
                            values['historical'] = macro(y,pred,range(6,cut))
                        for key,mask in [('old',y[take]<6),('historical',y[take]>=6)]:
                            if mask.any():
                                tr = transitions(y[take],pred[take],past[arm],mask,cut)
                                groups.append(dict(rowid,group=key,**tr))
                                values[key+'_retention'] = tr['retention']
                if arm in hit:
                    for num in (2,5):
                        values['top'+str(num)] = 100*hit[arm][:,:num].any(1).mean()
                units.append(dict(rowid,**values))
                for j,(accuracy,count) in enumerate(zip(m['class_recall'],m['class_counts'],strict=True)):
                    peak = max(peaks.get((arm,j),0.),accuracy)
                    peaks[arm,j] = peak
                    devices.append(dict(rowid,tx=names[j],count=count,recall=100*accuracy,
                         first=None if terminal else arrived.setdefault(j,n),
                         forgetting=None if terminal else 100*(peak-accuracy)))
                for key,axis in [('scene',scenes),('day',days)]:
                    for value in np.unique(axis[q]):
                        mask = axis[q]==value
                        sm = metrics(y[mask],pred[mask],len(names))
                        slices.append(dict(rowid,axis=key,value=int(value),count=sm['count'],
                            **{j:sm[j]*100 if sm[j] is not None else None for j in
                               ('old_macro_accuracy','new_macro_accuracy','H_macro','macro_f1')}))
                for ref in (('R42','forward') if terminal else ('R42',) if arm=='forward' else ()):
                    for group,mask in [('old',y<6),('new',y>=6)]:
                        if mask.any():
                            good,was = pred==y,table[ref]==y
                            wins = int((mask&good&~was).sum())
                            losses = int((mask&~good&was).sum())
                            pairs.append(dict(rowid,ref=ref,group=group,count=int(mask.sum()),wins=wins,
                                  losses=losses,net=wins-losses,changed=int((mask&(pred!=table[ref])).sum())))
            last,past,cut = q,table,6+n
    blocks = defaultdict(list)
    for r in units:
        blocks[r['k'],r['n'],r['arm']].append(r)
    summary = []
    expected = {(u['pool'],u['episode'],u['rx']) for u in cfg['units']}
    for (k,n,arm),values in sorted(blocks.items()):
        require(len(values)==len(expected) and {(r['pool'],r['episode'],r['rx']) for r in values}==expected,
                'Missing pool or receiver')
        common = set.intersection(*(set(v) for v in values))-set(ident)-{'n','arm'}
        summary.append(dict(k=k,n=n,arm=arm,units=len(values),**{a:float(np.mean([r[a] for r in values]))
                for a in sorted(common) if all(r[a] is not None for r in values)}))
    for name,rows in [('units',units),('devices',devices),('retention',groups),('paired',pairs),('slices',slices),
                      ('costs',costs),('summary',summary)]:
        csv_file(out,name+'.csv',rows)
    write(out/'verdict.json',dict(status='SCORED',receiver_budget_rows=len(cfg['units']),
        scope='P2 raw, '+','.join(sorted({p+' '+e for p,e,_ in expected})),readout=cfg.get('readout','spectral'),
        paired_stages=sum(r['arm']=='forward' for r in units),reverse_endpoints=sum(r['arm']=='reverse' for r in units),
        total_final_queries=sum(r['count'] for r in units if r['arm']=='forward' and r['n']==20)))
