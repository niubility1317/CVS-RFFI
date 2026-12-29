"""Independent score-only process after a row's V, two test sets and both enrollment paths."""
from pathlib import Path
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from .rffi_ground import context,baseline_config
from .score import metrics,triage,development_p0,P0_SUBSETS
from .aligned_score import low_far
from .rffi_score import macro_f1,auc_cells


def validate(out,row,cfg,project,contract,files):
    done=read(out/'predicted.json')
    require(done['method']==row and done['seed']==cfg['seed'] and not done['truth_read']
            and not done['query_fit'],'Missing frozen row')
    ids = None
    paired = {}
    arms = dict(cpar=['CPAR','R88+CPAR','CPAR-claim'],jr=['R88+SIA','JR-NCM'],
                ho=['HoRFFI','R88+Ho','Ho-k5'],audit=['CPAR','JRFFP-SC','R88+CPAR','R88+SIA','R88+CPAR-claim'])
    roster = []
    for view in ('practical','clean'):
        for j,n in enumerate(cfg['stages']):
            with np.load(out/f'{view}-{n}.npz',allow_pickle=False) as b:
                if ids is None:
                    ids = b['ids']
                if view=='practical':
                    require(b['names'].tolist()[:len(roster)]==roster,'Changed old order')
                    roster = b['names'].tolist()
                expected = set(arms[row])
                if row=='jr' and n==6:
                    expected.add('JR-original6')
                if row=='audit' and view=='clean':
                    expected.update(['CPAR-Qonly','JRFFP-SC-Qonly'])
                sid = cfg['splits'][j] if view=='practical' else f'osr-dev-20261227-clean-k5-c{n}'
                require(np.array_equal(ids,b['ids']) and len(set(ids))==len(ids)==1728
                        and b['names'].tolist()==roster[:n] and str(b['split'])==sid
                        and len(set(roster[:n]))==n and set(b['arms'].tolist())==expected and
                        b['y'].shape==b['score'].shape==(len(expected),len(ids)) and
                        np.isfinite(b['score']).all() and b['y'].min()>=0 and b['y'].max()<n,'Missing blind table')
                paired[view,n]={str(k):(p,s) for k,p,s in zip(b['arms'],b['y'],b['score'],strict=True)}
            if view=='practical':
                with np.load(project/'runs'/cfg['baseline_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                    require(np.array_equal(ids,f['ids']) and f['names'].tolist()==roster and str(f['split'])==sid,
                            'Bad original OSR pairing')
                    ref=f['score'][:,f['arms'].tolist().index(cfg['baseline_arm'])]
                    paired[view,n]['R158']=(f['y'],ref)
    if row!='audit':
        from experiments.cric_dura_comparison.evaluation import VIEWS,handle
        from experiments.pamf_open_ground.source import source_rows
        _,grid,_,_=source_rows(files,contract,'V')
        test=baseline_config(project,cfg,'predict')
        for scene in VIEWS:
            with np.load(out/('V_'+scene+'.npz'),allow_pickle=False) as v:
                ix=grid[:,:,:300 if scene=='clean' else 20].ravel()
                require(np.array_equal(v['ids'],np.asarray(contract['role_ids']['V'])[ix])
                        and v['pred'].shape==ix.shape and len(v['z'])==len(ix),'Wrong V index')
        for task in ['cross_rx','cross_both']:
            _,key,_=handle(test['tests'][task]['views_root'],contract['classes'])
            for scene in VIEWS:
                with np.load(out/f'{task}_{scene}.npz',allow_pickle=False) as b:
                    if row=='ho':
                        require(b['knn15'].shape==key.shape and b['knn15'].min()>=0 and b['knn15'].max()<6,
                                'Ground nearest-neighbor output incomplete')
                    require(np.array_equal(key,b['ids']) and b['pred'].shape==key.shape and
                            b['pred'].dtype.kind in 'iu' and b['pred'].min()>=0 and b['pred'].max()<6,
                            'Ground test incomplete')
    return ids,roster,paired


def ground_scores(cfg,project,out):
    from experiments.cric_dura_comparison.evaluation import metrics as closed, VIEWS
    from experiments.pamf_open_ground.metrics import evaluate
    parent=project/'runs'/cfg['ground_parent']/'readouts'/cfg['ground_label']
    baseline=read(parent/'scores/scores.json')
    require(baseline['row_id']==cfg['ground_label'] and baseline['model_seed']==cfg['seed']
            and baseline['truth_last'],'Wrong PAMF comparator')
    target=baseline_config(project,cfg,'score')
    results,proxy = [],[]
    freeze=read(out/'freeze.json')
    original=read(project/'runs'/cfg['ground_release']/('original_'+str(cfg['seed']))/'complete.json')
    for scene in VIEWS:
        with np.load(out/('V_'+scene+'.npz'),allow_pickle=False) as v:
            grid=v['z'].reshape(15,6,-1,v['z'].shape[1])
            label = np.arange(6).repeat(grid.shape[2])
            y=np.tile(label,15)
            score=evaluate(grid,freeze['proxy_threshold'],[])
            proxy.append(dict(scene=scene,**closed(y,v['pred'],6),proxy=score,
                       pamf_closed=original['metrics'][scene]['closed'],
                       pamf_proxy=original['metrics'][scene]['native']))
    for task in ('cross_rx','cross_both'):
        truth=read(target['tests'][task]['truth'])
        with np.load(out/f'{task}_clean.npz',allow_pickle=False) as f:
            records=[truth[str(i)] for i in f['ids']]
        y=np.asarray([r['label'] for r in records],np.int64)
        masks=[('overall','ALL',np.ones(len(y),bool))]
        for key in ('receiver','day','label'):
            g=np.asarray([str(r[key]) for r in records])
            masks.extend((key,str(k),g==k) for k in np.unique(g))
        for scene in VIEWS:
            with np.load(out/f'{task}_{scene}.npz',allow_pickle=False) as f:
                p=f['pred']
                if 'knn15' in f:
                    results.append(dict(task=task,scene=scene,axis='knn15',key='ALL',**closed(y,f['knn15'],6)))
            for axis,k,mask in masks:
                results.append(dict(task=task,scene=scene,axis=axis,key=k,**closed(y[mask],p[mask],6)))
    return dict(test=results,proxy=proxy,pamf=[r for r in baseline['results'] if r['readout']=='raw'
                                         and r['dimension']=='overall'])


def run(row):
    cfg,project,root,contract,files=context()
    out=root/row
    ids,names,paired=validate(out,row,cfg,project,contract,files)
    print('COVERAGE_VERIFIED',row,flush=True)
    truth=read(project/'runs'/cfg['reference_run']/'private/truth.json')
    idx={v['id']:v for v in truth['queries']}
    require(set(idx)==set(ids) and len(truth['queries'])==len(ids) and names==truth['roster'][:26],
            'Mismatched roster')
    y,day,scene=[np.array([idx[x][key] for x in ids]) for key in ('y','day','scene')]
    require(np.array_equal(np.bincount(y),np.full(36,48)) and set(scene)==set(P0_SUBSETS[1:]),
            'Wrong truth panel')
    rows,devices,comparisons,previous=[],[],[],{}
    for view in ('practical','clean'):
        subsets={'all':np.ones(len(y),bool)}
        for g in ([day,scene] if view=='practical' else [day]):
            subsets.update({str(v):g==v for v in np.unique(g)})
        last=0
        for n in cfg['stages']:
            for arm,(p,s) in paired[view,n].items():
                accept,hit,known=s>=0,p==y,y<n
                for label,m in subsets.items():
                    key=view,arm,label
                    rec=metrics(y[m],n,p[m],s[m],truth['near'][str(n)],last,previous.get(key),26)
                    if label=='all':
                        rec.update(**triage(y,n,p,s),macro_f1=macro_f1(y,n,p,accept),
                                   correct_at_far10=low_far(y,n,hit,s),
                                   known_median=float(np.median(s[known])),unknown_median=float(np.median(s[~known])),
                                   correct_median=float(np.median(s[hit])) if hit.any() else None)
                    rows.append(dict(path=view,n=n,subset=label,arm=arm,**rec))
                    previous[key]=accept[m],hit[m]
                for k,tx in enumerate(truth['roster']):
                    m=y==k
                    devices.append(dict(path=view,n=n,arm=arm,tx=tx,count=int(m.sum()),
                        closed=float(hit[m].mean()) if k<n else None,
                        correct=float((hit&accept)[m].mean()) if k<n else None,
                        accept=float(accept[m].mean()),role='old' if k<6 else 'new' if k<n else
                        'future' if k<26 else 'permanent'))
                ref='R158' if view=='practical' else arm
                if ref not in paired['practical',n] or arm=='R158':
                    continue
                q,t=paired['practical',n][ref]
                delta=auc_cells(y,n,s)-auc_cells(y,n,t)
                rng=np.random.default_rng(cfg['seed']+n)
                lo,hi=np.quantile(delta[rng.integers(n,size=(2000,n,1)),rng.integers(36-n,size=(2000,1,36-n))].mean((1,2)),[.025,.975])
                ok,other=accept&hit,(t>=0)&(q==y)
                comparisons.append(dict(path=view,n=n,arm=arm,reference='practical/'+ref,
                    delta=float(delta.mean()),low=float(lo),high=float(hi),correct_gain=int((ok&~other).sum()),
                    correct_lost=int((other&~ok).sum()),unknown_added=int((~known&accept&(t<0)).sum()),
                    unknown_removed=int((~known&~accept&(t>=0)).sum())))
            last=n
    if row!='audit':
        write(out/'ground.json',ground_scores(cfg,project,out))
    write(out/'open.json',rows)
    write(out/'devices.json',devices)
    write(out/'paired.json',comparisons)
    p0={a:development_p0(rows,a,['practical'],cfg['stages']) for a in paired['practical',26]}
    write(out/'complete.json',dict(method=row,complete=True,p0=p0,count=len(rows),devices=len(devices),
                                  truth_last=True,queries=len(ids),development_only=True))
    print('SCORED',row,len(rows),p0,flush=True)


if __name__=='__main__':
    run(sys.argv[1])
