"""Independent truth-side comparison. No imports from this module during fitting."""
import numpy as np
from pathlib import Path
from .io import read,write,require
from .scalr_dual import folder
from .scalr_dura_score import rates
from .scalr_dual_score import os_metrics,weights
from .scalr_shared_score import csv_file,macro,transitions


def compare(y,old,new,mask):
    a,b = (z==y for z in (old,new))
    wins = int((~a&b&mask).sum())
    losses = int((a&~b&mask).sum())
    return dict(count=int(mask.sum()),wins=wins,losses=losses,net=wins-losses)


def open_bounds(y,n,p,s):
    order = np.argsort(-s,kind='stable')
    end = np.r_[np.diff(s[order])!=0,True]
    k,u = weights(y,y<n),weights(y,y>=n)
    hit = p==y
    def curve(v):
        return np.r_[0,np.cumsum(v[order])[end]]
    good,accept,far = curve(k*hit),curve(k),curve(u)
    return dict(A_at10=100*max(good[far<=.1+1e-12]),
                max_R=100*(1-min(far[(accept>=.9-1e-12)&(good>=k@hit-.02-1e-12)])))


def by_change(meta,roles,y,pred,rho):
    """Predefined diagnostic bands. Never used in fitting, calibration or prediction."""
    group = np.digitize(rho,[.7,.9,.99])
    result = []
    methods = [('raw','pagr'),('direct','transfer'),('native','continuity'),
               ('native','trust'),('stack_direct','stack'),('mem_direct','memory')]
    if 'guarded' in pred:
        methods.append(('guard_direct','guarded'))
    if 'background' in pred:
        methods.append(('bg_direct','background'))
    if 'spectral_domain' in pred:
        methods.append(('sd_direct','spectral_domain'))
    if 'prefix_evidence' in pred:
        methods.append(('pe_direct','prefix_evidence'))
    if 'originals' in pred:
        methods.append(('orig_direct','originals'))
    for idx,label in enumerate(('[0,.7)','[.7,.9)','[.9,.99)','[.99,1]')):
        for tag,mask in [('all',np.ones(len(y),bool)),*roles]:
            keep = mask & (group==idx)
            if not keep.any():
                continue
            for a,b in methods:
                result.append(dict(meta,group=tag,coherence=label,baseline=a,arm=b,
                              base_correct=int((pred[a][keep]==y[keep]).sum()),
                              paired_correct=int((pred[b][keep]==y[keep]).sum()),
                              **compare(y,pred[a],pred[b],keep)))
    return result


def score(cfg,rt,root,*,fresh=False):
    require(read(root/'predictions_complete.json')==dict(status='ALL_PREDICTIONS_FIXED',truth_read=False),
            'Truth unavailable before freeze')
    out = root/'results'
    out.mkdir()
    tables = {k:[] for k in ('units','devices','slices','pairs','retained','errors','costs',
                             'donors','osr','roles','osr_devices','osr_slices','osr_changes','replay','links','link_roles')}
    if fresh:
        tables['coherence'] = []
    arms = cfg['arms']
    target = cfg.get('primary','transfer')
    for u in cfg['units']:
        d = folder(root/u['pool'] if fresh else root,u)
        if not fresh:
            ref = folder(root.parent/cfg['reference'],u)
        rx = u['rx']
        opened = u['scope']=='open'
        info = read(d/'complete.json')
        starting,prior,accepted = {},{},{}
        if opened:
            truth = read(root.parent/cfg['open_source']/'private/truth.json')
            refs = {t['id']:t for t in truth['queries']}
        else:
            source = Path(rt['data_root'])/'score_only'/u['pool']/u['episode']/(rx+'.npz')
            with np.load(source,allow_pickle=False) as z:
                labels,days,scenes = (z[k] for k in ('labels','days','scene_indices'))
        for row in info['rows']:
            n = row['n']
            size,cut = 6+n,{0:0,5:6,10:11,20:16}[n]
            meta = dict(scope=u['scope'],rx=rx,classes=size)
            if fresh:
                meta.update(pool=u['pool'],episode=u['episode'])
            tables['costs'].append(dict(meta,**row,query_s_shared=info['query_s'],peak_mib=info['peak_mib']))
            with np.load(d/f'pred-{n}.npz',allow_pickle=False) as z:
                names,ids = z['names'].tolist(),z['ids']
                if fresh:
                    rho = z['coherence']
                pred = {a:z[a] for a in arms}
                restricted = {a:z['old_'+a] for a in arms}
                if n:
                    new_only = {a:z['new_'+a] for a in arms}
                if opened:
                    gates = {a:z['gate_'+a] for a in arms}
                    link_data = {v:(z['choice_'+v],z['score_'+v]) for v in cfg.get('links',[])}
            if not fresh:
                with np.load(ref/f'pred-{n}.npz',allow_pickle=False) as old:
                    require(np.array_equal(old['ids'],ids) and old['names'].tolist()==names,'Unpaired reference')
                    for a in ('raw','pagr','dual','mean','rank'):
                        tables['replay'].append(dict(meta,arm=a,count=len(ids),changed=int((pred[a]!=old[a]).sum())))
            if opened:
                require(names==truth['roster'][:size] and set(ids)==set(refs),'Open identity mismatch')
                records = [refs[i] for i in ids]
                y = np.array([r['y'] for r in records])
                strata = [(k,np.array([r[k] for r in records])) for k in ('day','scene')]
                with np.load(root.parent/cfg['osr']/'osr'/f'pred-{size}.npz',allow_pickle=False) as past:
                    require(np.array_equal(past['ids'],ids) and np.array_equal(past['y'],pred['raw'])
                        and np.array_equal(past['score'][:,list(past['arms']).index(cfg['gate'])],gates['raw']),
                        'Wrong default OSR binding')
            else:
                y = labels[ids]
                strata = [('day',days[ids]),('scene',scenes[ids])]
            if fresh:
                require(not opened and ((y>=0)&(y<size)).all(),'Invalid closed role')
            known = y<size
            require(np.array_equal(np.unique(y[known]),np.arange(size)),'Missing classes')
            old,new = y<6,(y>=6)&known
            roles = [('old',old),('new',new),('history',(y>=6)&(y<cut)),('batch',(y>=cut)&known if n else y<0)]
            if fresh:
                tables['coherence'].extend(by_change(meta,roles,y,pred,rho))
            loc = {v:i for i,v in enumerate(ids)}
            if n:
                ix = np.asarray([loc[v] for v in last_ids])
                require(np.array_equal(y[ix],last_y),'Changing truth across prefixes')
            for a,p in pred.items():
                key = dict(meta,arm=a)
                metrics = rates(y[known],p[known],n)
                if not n:
                    starting[a] = metrics['old']
                strict = macro(y,restricted[a],range(6))
                nr = macro(y,new_only[a],range(6,size)) if n else None
                batch = macro(y,p,range(cut,size)) if n else None
                history = macro(y,p,range(6,cut)) if cut>6 else None
                tables['units'].append(dict(key,**metrics,B=starting[a],old_only=strict,new_only=nr,
                    loss=starting[a]-metrics['old'],internal=starting[a]-strict,
                    displacement=strict-metrics['old'],batch=batch,history=history))
                for i,name in enumerate(names):
                    mask = y==i
                    tables['devices'].append(dict(key,tx=name,count=int(mask.sum()),recall=100*(p[mask]==i).mean()))
                for group,mask in roles:
                    if not mask.any():
                        continue
                    wrong = mask & (p!=y)
                    tables['errors'].append(dict(key,group=group,count=int(mask.sum()),
                        correct=int((mask&~wrong).sum()),to_old=int((wrong&(p<6)).sum()),
                        to_new=int((wrong&(p>=6)).sum())))
                    if n and group in ('old','history'):
                        tables['retained'].append(dict(key,group=group,
                            **transitions(y[ix],p[ix],prior[a],mask[ix],cut)))
                    if a!=target:
                        tables['pairs'].append(dict(key,group=group,**compare(y,p,pred[target],mask)))
                prior[a] = p
                for axis,values in strata:
                    for val in np.unique(values):
                        select = values==val
                        mask = select&known
                        if mask.any():
                            tables['slices'].append(dict(key,axis=axis,value=val,**rates(y[mask],p[mask],n)))
                        if opened and mask.any() and (~known&select).any():
                            tables['osr_slices'].append(dict(key,axis=axis,value=val,
                                **os_metrics(y[select],size,p[select],gates[a][select])))
                if opened:
                    s = gates[a]
                    hit,ok = p==y,s>=0
                    tables['osr'].append(dict(key,**os_metrics(y,size,p,s),**open_bounds(y,size,p,s)))
                    for group,mask in roles + [('permanent',y>=26),('future',(y>=size)&(y<26)),
                                               ('near',np.isin(y,truth['near'][str(size)]))]:
                        if not mask.any():
                            continue
                        wt = weights(y,mask)
                        joint = 100*(wt@(~accepted[a]&hit&ok)) if group=='batch' else None
                        tables['roles'].append(dict(key,group=group,count=int(mask.sum()),
                            closed=100*(wt@hit),accept=100*(wt@ok),correct=100*(wt@(ok&hit)),
                            reject_to_correct=joint))
                    accepted[a] = ok
                    for i,name in enumerate(truth['roster']):
                        m = y==i
                        tables['osr_devices'].append(dict(key,tx=name,known=i<size,count=int(m.sum()),
                            accept=100*ok[m].mean(),correct=100*(ok&hit)[m].mean()))
                    first = gates['raw']>=0
                    for group,mask in [('known',known),('unknown',~known),*roles]:
                        if mask.any():
                            tables['osr_changes'].append(dict(key,group=group,
                                gained=int((mask&(ok&hit)&~(first&(pred['raw']==y))).sum()),
                                lost=int((mask&~(ok&hit)&(first&(pred['raw']==y))).sum()),
                                extra_accept=int((mask&ok&~first).sum()),extra_reject=int((mask&~ok&first).sum())))
            if n and 'before0' in pred:
                # Hold out each test identity as a donor in the specific nuisance estimate.
                tags = ('before','after','bg_before','bg_after','sd_before','sd_after')
                for tag in (k for k in tags if k+'0' in pred):
                    p = np.where(y%2==0,pred[tag+'0'],pred[tag+'1'])
                    tables['donors'].append(dict(meta,arm=tag,old=macro(y,p,range(6)),
                        batch=np.mean([macro(y,pred[tag+str(i)],range(cut,size)) for i in (0,1)])))
            if opened and cfg.get('links'):
                # Identical reference acceptance and intersection are integration controls,
                # never used to replace the native operating point or update classifier state.
                for link,(j,s) in link_data.items():
                    same = (s>=0)==(gates['raw']>=0)
                    if link!='both_required':
                        require(same.all(),'Unexpected change to reference acceptance')
                    tables['links'].append(dict(meta,link=link,**os_metrics(y,size,j,s),
                        **open_bounds(y,size,j,s),changed_accept=int((~same).sum()),
                        changed_identity=int(((j!=pred['raw']) & (s>=0)).sum())))
                    for group,mask in roles:
                        if mask.any():
                            w = weights(y,mask)
                            tables['link_roles'].append(dict(meta,link=link,group=group,
                                raw_hits=int(((pred['raw']==y)&(gates['raw']>=0)&mask).sum()),
                                correct=int(((j==y)&(s>=0)&mask).sum()),count=int(mask.sum()),
                                accept=100*(w@(s>=0)),correct_accept=100*(w@((j==y)&(s>=0)))))
            last_ids,last_y = ids,y
    tables['summary'] = []
    for n in cfg['sessions']:
        for a in arms:
            rows = [r for r in tables['units'] if r['scope']=='closed' and r['classes']==n+6 and r['arm']==a]
            group = dict(classes=n+6,arm=a,units=len(rows),correct=sum(r['correct'] for r in rows))
            for k in ('old','new','H','f1','floor','B','old_only','new_only','loss','internal',
                      'displacement','history','batch'):
                group[k] = None if rows[0][k] is None else float(np.mean([r[k] for r in rows]))
            tables['summary'].append(group)
    for name,rows in tables.items():
        if rows:
            csv_file(out,name+'.csv',rows)
    write(out/'verdict.json',dict(status='SCORED',paired_checks=len(tables['replay']),
          changes=sum(r['changed'] for r in tables['replay']),rows=len(tables['units']),
          open_rows=len(tables['osr']),candidate=target,gate=cfg['gate']))
