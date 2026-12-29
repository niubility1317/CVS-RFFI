"""Independent equivalence and cost report. No query-level outputs leave the run."""
from pathlib import Path
import numpy as np

from .io import read,write,require
from .scalr_ready_budget import FIELDS,SESSIONS,parent
from .scalr_shared_score import csv_file


def summary(items):
    x={k:np.concatenate([item[k] for item in items]) for k in items[0]}
    out=dict(count=len(x['fast']),faster=int((x['fast']<x['ref']).sum()),
             rank_changes=int(x['rank_changed'].sum()),nonclose=int((x['allclose']!=1).sum()),
             max_error=float(x['max_error'].max()))
    for tag,v in [('ref',x['ref']),('fast',x['fast']),('front',x['front']),
                  ('ref_total',x['front']+x['ref']),('fast_total',x['front']+x['fast'])]:
        for p in (50,95):
            out[f'{tag}_p{p}']=float(np.percentile(1000*v,p))
    out['ratio']=out['ref_p50']/out['fast_p50']
    return out


def score(cfg,rt,root):
    require(read(root/'predictions_complete.json')==dict(status='ALL_PREDICTIONS_FIXED',truth_read=False),
            'No comparison or truth before prediction freeze')
    dest=root/'results'
    dest.mkdir()
    rows,checks,by_stage=[],[],{}
    for u in cfg['units']:
        path=parent.leaf(root,u)
        ref=parent.leaf(root.parent/cfg['source'],u)
        info=read(path/'complete.json')
        with np.load(Path(rt['data_root'])/'score_only'/u['pool']/u['episode']/(u['rx']+'.npz'),allow_pickle=False) as z:
            labels=z['labels']
        for r,n in zip(info['rows'],SESSIONS,strict=True):
            key=dict(rx=u['rx'],k=u['k'],classes=6+n)
            with np.load(path/f'pred-{n}.npz',allow_pickle=False) as f, np.load(ref/f'pred-{n}.npz',allow_pickle=False) as old:
                require(np.array_equal(f['names'],old['names']) and str(f['sid'])==str(old['sid']),
                        'Different registration')
                order={v:j for j,v in enumerate(old['ids'])}
                ids=f['ids']
                take=[order[v] for v in ids]
                y=labels[ids]
                for tag in FIELDS:
                    a,b,c=f['ref_'+tag],f[tag],old[tag][take]
                    checks.append(dict(key,method=tag,count=len(y),different=int((a!=b).sum()),
                                       frozen_different=int((b!=c).sum()),correct=int((b==y).sum()),
                                       old_correct=int((a==y).sum()),frozen_correct=int((c==y).sum())))
                metrics={k:f[k] for k in ('ref','fast','front','max_error','allclose','rank_changed')}
                by_stage.setdefault((u['k'],6+n),[]).append(metrics)
                rows.append(dict(key,**summary([metrics]),prep_s=r['prep_s'],load_s=info['load_s'],
                                 projection_mib=r['projection_bytes']/2**20,peak_mib=info['peak_mib']))
    table=[dict(k=k,classes=c,**summary(block)) for (k,c),block in sorted(by_stage.items())]
    require(len(table)==15 and len(rows)==30 and len(checks)==120 and sum(r['count'] for r in table)==576,
            'Incomplete timing comparison')
    csv_file(dest,'timing.csv',rows)
    csv_file(dest,'checks.csv',checks)
    csv_file(dest,'summary.csv',table)
    write(dest/'verdict.json',dict(status='SCORED',rows=len(rows),packets=sum(r['count'] for r in table),
          rank_changes=sum(r['rank_changes'] for r in table),nonclose=sum(r['nonclose'] for r in table),
          score_max=max(r['max_error'] for r in table),different=sum(r['different'] for r in checks),
          frozen_different=sum(r['frozen_different'] for r in checks),
          faster=sum(r['faster'] for r in table),final_faster=all(r['ratio']>1 for r in rows if r['classes']==26)))
