"""Independent truth-side scoring for the dual-window and enrollment ablations."""
from pathlib import Path
import numpy as np
from .scalr_dura_score import rates
from .scalr_shared_score import csv_file
from .scalr_dual import folder,ARMS,GATES
from .io import read,write,require


def weights(y,mask):
    w=np.zeros(len(y))
    _,i,c=np.unique(y[mask],return_inverse=True,return_counts=True)
    if len(c):
        w[mask]=1/(len(c)*c[i])
    return w


def area(score,pos,neg):
    ix=np.argsort(-score,kind='stable')
    ends=np.r_[np.diff(score[ix])!=0,True]
    x,y=[np.r_[0.,np.cumsum(w[ix])[ends]] for w in (neg,pos)]
    return float(100*np.diff(x)@((y[1:]+y[:-1])/2))


def os_metrics(y,n,pred,score):
    known=y<n
    k,u=weights(y,known),weights(y,~known)
    hit,accept=pred==y,score>=0
    b,c,a=100*(k@hit),100*(k@accept),100*(k@(hit&accept))
    r=100*(u@~accept)
    return dict(B=b,C=c,A=a,R=r,loss=b-a,H=2*a*r/(a+r) if a+r else 0.,
                AUROC=area(score,k,u),OSCR=area(score,k*hit,u),
                true_accept=int((hit&accept).sum()),missed=int((hit&~accept).sum()),
                false_accept=int((~known&accept).sum()),wrong_accept=int((known&~hit&accept).sum()),
                known=int(known.sum()),unknown=int((~known).sum()))


def score(cfg,rt,root):
    require(read(root/'predictions_complete.json')['status']=='ALL_PREDICTIONS_FIXED','No truth before freeze')
    out=root/'results'
    out.mkdir()
    tables={n:[] for n in ('units','devices','slices','pairs','open','open_roles','open_changes',
                            'open_devices','open_slices','open_identity','costs','agreement')}
    for u in cfg['units']:
        d=folder(root,u)
        rx,mode=u['rx'],u['mode']
        done=read(d/'complete.json')
        if u['scope']=='open':
            truth=read(root.parent/cfg['open_source']/'private/truth.json')
            refs={t['id']:t for t in truth['queries']}
            prior={}
        else:
            path=Path(rt['data_root'])/'score_only'/u['pool']/u['episode']/(rx+'.npz')
            with np.load(path,allow_pickle=False) as z:
                labels,days,scenes=(z[k] for k in ('labels','days','scene_indices'))
            initial={}
        for n,row in zip(cfg['sessions'],done['rows'],strict=True):
            ref=dict(mode=mode,rx=rx,classes=n+6)
            tables['costs'].append(dict(ref,**row,query_s_shared=done['query_s']))
            with np.load(d/f'pred-{n}.npz',allow_pickle=False) as z:
                ids=z['ids']
                names=z['names'].tolist()
                preds={a:z[a] for a in ARMS}
                limited={a:z['old_'+a] for a in ARMS}
                if u['scope']=='open':
                    scores={g:z['gate_'+g] for g in GATES}
            if u['scope']=='closed':
                y=labels[ids]
                old=y<6
                require(len(np.unique(y))==6+n,'Missing registered class')
                for a,p in preds.items():
                    metrics=rates(y,p,n)
                    if n==0:
                        initial[a]=metrics['old']
                    restricted=rates(y[old],limited[a][old],0)['old']
                    key=dict(ref,arm=a)
                    tables['units'].append(dict(key,**metrics,B=initial[a],loss=initial[a]-metrics['old'],
                                               internal=initial[a]-restricted,displacement=restricted-metrics['old']))
                    for i,name in enumerate(names):
                        mask=y==i
                        tables['devices'].append(dict(key,tx=name,count=int(mask.sum()),recall=100*(p[mask]==i).mean()))
                    for axis,values in [('day',days[ids]),('scene',scenes[ids])]:
                        for value in np.unique(values):
                            sel=values==value
                            tables['slices'].append(dict(key,axis=axis,value=value,**rates(y[sel],p[sel],n)))
                    for b in ('raw','pagr'):
                        if a==b:
                            continue
                        was=preds[b]==y
                        hit=p==y
                        for role,mask in [('old',old),('new',~old)]:
                            if mask.any():
                                tables['pairs'].append(dict(key,baseline=b,role=role,count=int(mask.sum()),
                                    wins=int((mask&hit&~was).sum()),losses=int((mask&was&~hit).sum()),
                                    net=int(hit[mask].sum()-was[mask].sum())))
                continue
            size=6+n
            require(names==truth['roster'][:size] and set(ids)==set(refs),'OSR roster or query mismatch')
            t=[refs[i] for i in ids]
            y=np.array([r['y'] for r in t])
            known=y<size
            pred=preds['dual']
            hit=pred==y
            agree=preds['raw']==preds['pagr']
            last={6:0,11:6,16:11,26:16}[size]
            for a,p in preds.items():
                tables['open_identity'].append(dict(ref,arm=a,**rates(y[known],p[known],n)))
            for name,mask in [('correct',hit),('wrong_known',known&~hit),('unknown',~known)]:
                if mask.any():
                    tables['agreement'].append(dict(ref,group=name,count=int(mask.sum()),agreement=100*agree[mask].mean()))
            for g,s in scores.items():
                acc=s>=0
                key=dict(ref,gate=g)
                tables['open'].append(dict(key,**os_metrics(y,size,pred,s)))
                for name,mask in [('old',y<6),('history',(y>=6)&(y<last)),('batch',(y>=last)&known if last else y<0),
                                  ('future',(y>=size)&(y<26)),('permanent',y>=26),
                                  ('near',np.isin(y,truth['near'][str(size)]))]:
                    if not mask.any():
                        continue
                    wt=weights(y,mask)
                    joint=None
                    if name=='batch':
                        joint=100*(wt@(~prior[g]&acc&hit))
                    tables['open_roles'].append(dict(key,group=name,count=int(mask.sum()),accept=100*(wt@acc),
                                                    correct=100*(wt@(hit&acc)),reject_to_correct=joint))
                prior[g]=acc
                for i,name in enumerate(truth['roster']):
                    mask=y==i
                    tables['open_devices'].append(dict(key,tx=name,known=i<size,count=int(mask.sum()),
                                        accept=100*acc[mask].mean(),correct=100*(acc&hit)[mask].mean()))
                for axis in ('day','scene'):
                    v=np.array([r[axis] for r in t])
                    for val in np.unique(v):
                        mask=v==val
                        if known[mask].any() and (~known[mask]).any():
                            tables['open_slices'].append(dict(key,axis=axis,value=val,
                                 **os_metrics(y[mask],size,pred[mask],s[mask])))
            before,after=scores['add']>=0,scores['consistent']>=0
            for role,mask in [('correct',hit),('wrong_known',known&~hit),('unknown',~known)]:
                tables['open_changes'].append(dict(ref,group=role,extra_accept=int((mask&~before&after).sum()),
                                                   extra_reject=int((mask&before&~after).sum())))
    summary=[]
    for mode in ('legacy','aligned'):
        for n in cfg['sessions']:
            for a in ARMS:
                block=[r for r in tables['units'] if r['mode']==mode and r['arm']==a and r['classes']==n+6]
                require(len(block)==2,'Incomplete pair')
                summary.append(dict(mode=mode,classes=6+n,arm=a,**{
                    k:(sum(t[k] for t in block) if k in ('count','correct') else np.mean([t[k] for t in block]))
                    for k,v in block[0].items() if k not in ('mode','rx','arm','classes') and v is not None}))
    tables['summary']=summary
    for name,records in tables.items():
        csv_file(out,name+'.csv',records)
    write(out/'verdict.json',dict(status='SCORED',closed_rows=len(tables['units']),open_rows=len(tables['open']),
          closed_queries_per_window=sum(r['count'] for r in summary if r['mode']=='legacy' and r['arm']=='dual'
                                        and r['classes']==26),open_queries_per_window=1728))
