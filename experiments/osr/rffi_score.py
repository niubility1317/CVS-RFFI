"""Blind binding before truth-side scoring. R158 historical margins are never refit."""
import sys
import numpy as np

from experiments.pamf_phase2_practical.io import read, write, require
from .aligned_predict import check_config
from .aligned_score import low_far
from .score import metrics, triage, development_p0, P0_SUBSETS

ARMS = ('OSR-R158','CPAR','JRFFP-SC','R88+CPAR','R88+SIA','R88+CPAR-claim')


def aligned(a, ids, names, sid):
    require(np.array_equal(a['ids'],ids) and a['names'].tolist()==names
            and str(a['split'])==sid, 'Nonmatching query, roster or stage')


def bind(c, root):
    check_config(c)
    out = root/'osr'
    done = read(out/'complete.json')
    reference = root.parent/c['baseline_ref']
    head = root.parent/c['classifier_ref']/'practical'
    r88 = read(head/'complete.json')
    base = read(reference/'osr/complete.json')
    require(done['config']==c and r88['module']=='R88/neighbor' and r88['input_path']=='S0Q0'
            and all(not f['query_fit'] and not f['truth_read'] for f in (done,r88,base))
            and all(f['model_seed']==c['seed'] and f['parent']==c['parent'] for f in (r88,base)),
            'Wrong prediction source')
    expected = [(n, sid, tag, 1728) for n,sid in zip(c['stages'],c['splits']) for tag in ('cpar','jr')]
    require([(r['classes'],r['split'],r['method'],r['query_count']) for r in done['records']]==expected,
            'Incomplete experiment')
    tables, ids, prefix = {}, None, []
    for n,sid in zip(c['stages'],c['splits'],strict=True):
        with np.load(head/f'pred-{n}.npz',allow_pickle=False) as a:
            if ids is None:
                ids = a['ids']
            names, p = a['names'].tolist(), a['y']
            aligned(a,ids,names,sid)
            require(len(set(ids))==len(ids)==1728 and str(a['arm'])=='neighbor'
                    and len(set(names))==len(names)==n and names[:len(prefix)]==prefix,'Wrong names')
            prefix = names
        with np.load(reference/'osr'/f'pred-{n}.npz',allow_pickle=False) as b:
            aligned(b,ids,names,sid)
            require(np.array_equal(p,b['y']), 'R158 nomination changed')
            baseline = b['score'][:,b['arms'].tolist().index(c['baseline_arm'])]
        row = np.arange(len(ids))
        arms = {'OSR-R158': (p,baseline)}
        for key, tag in [('cpar','CPAR'),('jr','JRFFP-SC')]:
            with np.load(out/f'{key}-{n}.npz',allow_pickle=False) as f:
                aligned(f,ids,names,sid)
                pred, scores = f['native'],f['margins']
            require(scores.shape==(len(ids),n) and np.isfinite(scores).all(),'Invalid score table')
            arms[tag] = (pred,scores[row,pred])
            if key=='cpar':
                require(np.array_equal(pred,scores.argmax(1)) or
                        np.array_equal(scores[row,pred],scores.max(1)), 'CPAR minimum differs')
                arms['R88+CPAR'] = (p,scores.max(1))
                arms['R88+CPAR-claim'] = (p,scores[row,p])
            else:
                arms['R88+SIA'] = (p,scores[row,p])
        for pred, score in arms.values():
            require(pred.shape==score.shape==ids.shape and pred.dtype.kind in 'iu'
                    and ((pred>=0)&(pred<n)).all() and np.isfinite(score).all(),'Invalid decision')
        tables[n] = arms
        with (out/f'bound-{n}.npz').open('xb') as f:
            np.savez(f,ids=ids,names=names,split=sid,arms=ARMS,
                     y=np.stack([arms[k][0] for k in ARMS]),score=np.stack([arms[k][1] for k in ARMS]))
    print('BLIND_BIND_COMPLETE',len(ids),len(tables),flush=True)
    return ids,prefix,tables


def macro_f1(y,n,p,a):
    truth = np.minimum(y,n)
    chosen = np.where(a,p,n)
    cm = np.bincount(truth*(n+1)+chosen,minlength=(n+1)**2).reshape(n+1,n+1)
    return float((2*np.diag(cm)/(cm.sum(0)+cm.sum(1)).clip(min=1)).mean())


def auc_cells(y,n,s):
    # Rows are known TXs, columns are unknown TXs. Tied pairs receive half credit.
    z = s[np.argsort(y,kind='stable')].reshape(36,48)
    diff = z[:n,None,:,None] - z[None,n:,None,:]
    return (diff>0).mean((2,3)) + .5*(diff==0).mean((2,3))


def run(config):
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    c,_,root = runtime(config)
    ids,names,tables = bind(c,root)
    truth = read(root.parent/c['reference_run']/'private/truth.json')
    idx = {q['id']:q for q in truth['queries']}
    require(len(truth['queries'])==len(ids) and set(idx)==set(ids)
            and names==truth['roster'][:26],'Scorer mapping mismatch')
    y,day,scene = [np.array([idx[x][key] for x in ids]) for key in ('y','day','scene')]
    require(np.array_equal(np.bincount(y),np.full(36,48)) and set(scene)==set(P0_SUBSETS[1:]),
            'Missing device or scene')
    subsets = {'all':np.ones(len(y),bool)}
    for group in (day,scene):
        subsets.update({str(v):group==v for v in np.unique(group)})
    rows,devices,pairs = [],[],[]
    previous = {}
    last = 0
    rng = np.random.default_rng(c['seed'])
    for n,arms in tables.items():
        known = y<n
        ref, ref_score = arms['OSR-R158']
        ref_a = ref_score>=0
        ref_ok = ref_a & (ref==y)
        ref_cells = auc_cells(y,n,ref_score)
        ik = rng.integers(n,size=(2000,n,1))
        iu = rng.integers(36-n,size=(2000,1,36-n))
        for arm in ARMS:
            p,s = arms[arm]
            a,hit = s>=0,p==y
            for label,m in subsets.items():
                o = metrics(y[m],n,p[m],s[m],truth['near'][str(n)],last,previous.get((arm,label)),26)
                if label=='all':
                    o.update(correct_at_far10=low_far(y,n,hit,s),macro_f1=macro_f1(y,n,p,a),
                             **triage(y,n,p,s))
                rows.append(dict(path='practical',n=n,arm=arm,subset=label,**o))
                previous[arm,label] = a[m],hit[m]
            for k,name in enumerate(truth['roster']):
                m = y==k
                role = 'old' if k<6 else 'history' if k<last else 'batch' if k<n else 'future' if k<26 else 'permanent'
                devices.append(dict(n=n,arm=arm,tx=name,role=role,count=int(m.sum()),
                    B=float(hit[m].mean()) if k<n else None,A=float((hit&a)[m].mean()) if k<n else None,
                    C=float(a[m].mean()) if k<n else None,R=float((~a)[m].mean()) if k>=n else None))
            if arm!='OSR-R158':
                delta = auc_cells(y,n,s)-ref_cells
                lo,hi = np.quantile(delta[ik,iu].mean((1,2)),[.025,.975])
                ok = hit&a
                pairs.append(dict(n=n,arm=arm,vs='OSR-R158',auc_delta=float(delta.mean()),
                    lo=float(lo),hi=float(hi),correct_gained=int((ok&~ref_ok).sum()),
                    correct_lost=int((ref_ok&~ok).sum()),false_accept_added=int((~known&a&~ref_a).sum()),
                    false_accept_removed=int((~known&~a&ref_a).sum())))
        last = n
    out = root/'summary'
    for key,value in [('metrics',rows),('devices',devices),('pairs',pairs)]:
        write(out/(key+'.json'),value)
    passed = {a:development_p0(rows,a,c['paths'],c['stages']) for a in ARMS}
    write(out/'status.json',dict(complete=True,development_only=True,P0=passed,queries=len(ids),
          predictions=len(tables),arms=ARMS,capsule=c['capsule'],split_ids=c['splits'],
          costs=read(root/'osr/complete.json')))
    print('SCORED',len(ids),len(rows),len(devices),passed,flush=True)


if __name__=='__main__':
    run(sys.argv[1])
