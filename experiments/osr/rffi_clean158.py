"""Rebuild R158 from clean enrollment only; practical decisions are immutable references."""
import sys
from time import perf_counter
import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import aligned_forward as r
from .predict import take
from .rffi_transfer import inputs
from .rffi_compare import check_query


def current(seq,feature,fields):
    """Vectorize R158 Bank.verify_claim. Historical lower envelope is applied by run()."""
    (bank,model),cut = seq.stages[-1],seq.cuts[-1]
    short,edge = seq.unpack(fields)
    y = r.ramp.cond.witness(short)
    s,_,_,z = bank.gate.full(feature)
    plane = bank.table(s,z)[:,:,2]
    cross = bank.gate.kernel(feature,bank.gate.bank)[0].mean(0)
    signal = model.fit.score(cross,y)
    t = (signal[:,:,1]-model.cut[1])/model.scale[1]
    rescue = r.prev.scores(signal,z[:,:6],model.extra)[:,:,r.prev.DELETIONS.index('clipped')]
    i = seq.modes.index('joint')
    v = (seq.score(seq.ramps,edge)[:,:,i]-cut[0,i])/cut[1,i]
    return np.maximum(plane+np.tanh(.5*t)+np.tanh(.5*v),np.tanh(.5*rescue))


def run(config):
    from experiments.pamf_phase2_practical.scalr_pilot import _freeze
    from experiments.pamf_phase2_practical.r42_suite_worker import _restore,head_columns
    from experiments.pamf_phase2_practical.features import load_G
    c,rt,root = runtime(config)
    clean,cap,head = inputs(c,root.parents[1],'clean')
    out=root/'osr'
    out.mkdir()
    axis=root.parent/c['axis_ref']/'source-paired'
    m=read(axis/'frozen.json')
    require(m['model']=='axis_transfer' and m['source']==c['source_bank'] and m['parent']==c['parent']
            and m['path']=='paired' and m['seed']==c['pair_seed'] and not m['OE_TX_read']
            and m['target_reads']==m['query_reads']==m['OE_rows']==0 and m['holdout_rx_index']==8
            and m['fit_probes']==6912,'Wrong R47 basis')
    with np.load(axis/'basis.npz',allow_pickle=False) as file:
        require(set(file)=={'table'},'Unexpected source material')
        params=dict(file)
    reader,bridge,_=_freeze(c,rt)
    engine=load_G(rt,'cuda:0')
    columns=head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    def encode(x,restored):
        f,extra=r.parent.encode(reader,x,'cuda:0',c['batch'])
        return bridge.transform(f,restored=restored,old_columns=columns),f,extra
    def extract(x):
        restored=_restore(engine,x,'cuda:0',c['batch'],True)
        return r.parent.extract(x.copy(),restored,encode),r.paired(x,restored)
    probe=extract(np.random.default_rng(90).normal(size=(2,2,256)).astype('f'))
    require(all(np.isfinite(a).all() for a in probe),'Frozen front end smoke')
    print('R158_NO_QUERY_PASS',flush=True)
    seq,bank=r.Bank(),None
    costs=[]
    for n,sid in zip(clean['stages'],clean['splits'],strict=True):
        start=perf_counter()
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as b:
            add,tx,x=take(b,clean,sid,len(seq.names),n,seq.ids)
        feat,fields=extract(x)
        bank=r.parent.Membership.register(tx,add,feat.reshape(len(tx),5,r.parent.DEPTH,320),
                bank,params if bank is None else None,space=r.parent.SPACE)
        require(list(bank.names[:6])==rt['old_classes'],'Wrong base order')
        seq.register(bank,fields,add)
        bank.save(out/f'bank-{n}.npz')
        seq.save(out/f'joint-{n}.npz')
        check=seq.verify_claim(probe[0][0],probe[1][0],bank.names[-1],space=r.parent.SPACE)
        fast=current(seq,*probe)[0,-1]
        require(np.isclose(check['margin'],fast,atol=1e-5,rtol=1e-5),'Batched claim mismatch')
        costs.append(dict(n=n,sid=sid,seconds=perf_counter()-start))
        print('CLEAN_REGISTERED',n,flush=True)
    write(out/'enrollment.json',costs)
    with np.load(cap/'query.npz',allow_pickle=False) as b:
        check_query(b,seq.ids)
        ids=b['ids']
        feat,fields=extract(b['iq'])
    old=None
    for n,sid in zip(clean['stages'],clean['splits'],strict=True):
        state=r.Bank.load(out/f'joint-{n}.npz',out/f'bank-{n}.npz')
        table=np.concatenate([current(state,feat[i:i+48],fields[i:i+48]) for i in range(0,len(ids),48)])
        if old is not None:
            table[:,:old.shape[1]]=np.minimum(table[:,:old.shape[1]],old)
        require(table.shape==(len(ids),n) and np.isfinite(table).all(),'Incomplete scores')
        with np.load(head/f'pred-{n}.npz',allow_pickle=False) as a:
            require(a['names'].tolist()==list(state.names) and np.array_equal(ids,a['ids'])
                    and str(a['split'])==sid and str(a['arm'])=='neighbor','Unpaired clean nominations')
            p=a['y']
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=ids,names=state.names,split=sid,y=p,score=table[np.arange(len(ids)),p])
        old=table
        print('CLEAN_PRED',n,len(ids),flush=True)
    write(out/'complete.json',dict(truth_read=False,query_fit=False,records=costs,arm=r.PRIMARY))


def score(config):
    from .score import metrics,triage
    from .rffi_score import auc_cells,macro_f1
    from .aligned_score import low_far
    c,_,root=runtime(config)
    out=root/'osr'
    require(read(out/'complete.json')['arm']==c['baseline_arm']==r.PRIMARY,'Unfrozen R158')
    paired={}
    for n,sid in zip(c['stages'],c['splits'],strict=True):
        with np.load(out/f'pred-{n}.npz',allow_pickle=False) as a, \
                np.load(root.parent/c['baseline_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as b:
            if not paired:
                ids=a['ids']
            names=a['names'].tolist()
            require(len(ids)==len(set(ids))==1728 and np.array_equal(ids,a['ids'])
                    and np.array_equal(ids,b['ids']) and names==b['names'].tolist() and len(names)==n
                    and str(a['split'])==f'osr-dev-20261227-clean-k5-c{n}' and str(b['split'])==sid,
                    'Reference row mismatch')
            paired[n]=dict(clean=(a['y'],a['score']),
                           practical=(b['y'],b['score'][:,b['arms'].tolist().index(r.PRIMARY)]))
            for p,s in paired[n].values():
                require(p.shape==s.shape==ids.shape and np.isfinite(s).all() and p.min()>=0 and p.max()<n,
                        'Incomplete predictions')
    truth=read(root.parent/c['reference_run']/'private/truth.json')
    idx={a['id']:a for a in truth['queries']}
    require(set(idx)==set(ids) and names==truth['roster'][:26],'Bad truth row')
    y,days=[np.array([idx[i][key] for i in ids]) for key in ('y','day')]
    require(np.array_equal(np.bincount(y),np.full(36,48)),'Bad physical mapping')
    rows,previous,deltas,devices=[],{},[],[]
    last=0
    for n,results in paired.items():
        for view,(p,s) in results.items():
            hit,accept=p==y,s>=0
            for label,mask in [('all',np.ones(len(y),bool))]+[(str(v),days==v) for v in np.unique(days)]:
                rec=metrics(y[mask],n,p[mask],s[mask],truth['near'][str(n)],last,previous.get((view,label)),26)
                previous[view,label]=accept[mask],hit[mask]
                if label=='all':
                    rec.update(**triage(y,n,p,s),correct_at_far10=low_far(y,n,hit,s),macro_f1=macro_f1(y,n,p,accept))
                rows.append(dict(path=view,n=n,subset=label,arm='R158',**rec))
            for k,tx in enumerate(truth['roster']):
                m=y==k
                devices.append(dict(path=view,n=n,tx=tx,accept=float(accept[m].mean()),
                                    correct=float((accept&hit)[m].mean()) if k<n else None))
        delta=auc_cells(y,n,results['clean'][1])-auc_cells(y,n,results['practical'][1])
        rng=np.random.default_rng(c['seed']+n)
        lo,hi=np.quantile(delta[rng.integers(n,size=(2000,n,1)),rng.integers(36-n,size=(2000,1,36-n))].mean((1,2)),[.025,.975])
        deltas.append(dict(n=n,arm='R158',path='clean',reference='practical/R158',
                           delta=float(delta.mean()),low=float(lo),high=float(hi)))
        last=n
    for key,data in [('open',rows),('paired',deltas),('devices',devices)]:
        write(root/'summary'/(key+'.json'),data)
    write(root/'summary/status.json',dict(complete=True,queries=len(ids),stages=list(paired),rows=len(rows)))
    print('R158_CLEAN_SCORED',len(rows),flush=True)


if __name__=='__main__':
    (score if sys.argv[1]=='score' else run)(sys.argv[2])
