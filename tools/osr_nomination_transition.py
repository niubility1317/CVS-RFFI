"""Score-side decomposition of changes in ranking at registration, holding past nominees fixed first."""
import json
from pathlib import Path
import sys
import numpy as np
from experiments.osr.score import ranking,weights
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg,versions):
    runs=Path.cwd().parents[1]/'runs'
    prefix,last=cfg['run_id'].rsplit('-r',1)
    require(versions and versions==sorted(set(versions)) and versions[-1]==int(last),'Invalid comparison')
    roots={i:runs/(prefix+'-r'+str(i)) for i in versions}
    primary={}
    for i,root in roots.items():
        status=read(root/'summary/status.json')
        require(status['complete'] and status['candidate_conditioned'] and
                status['classifier_ref']==cfg['classifier_ref'],'Need completed, matching named predictions')
        primary[i]=status['primary']
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([r['id'] for r in truth['queries']])
    y=np.array([r['y'] for r in truth['queries']])
    days=np.array([r['day'] for r in truth['queries']])
    rows=np.arange(len(ids))
    out=[]
    prev={}
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def matched(f):
            require(str(f['split'])==sid and np.array_equal(f['ids'],ids)
                    and f['names'].tolist()==truth['roster'][:n],'Mismatched roster or query')
        with np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            matched(head)
            pred=head['y']
            require(str(head['arm'])=='neighbor' and ((0<=pred)&(pred<n)).all(),'Wrong R88 names')
        hit=y==pred
        for i,root in roots.items():
            with np.load(root/'osr'/f'choices-{n}.npz') as g,np.load(root/'osr'/f'pred-{n}.npz') as f:
                matched(g)
                matched(f)
                col=f['arms'].tolist().index(primary[i])-len(f['arms'])
                table=g['claims'][:,:,col]
                now=f['score'][:,col]
                require(np.array_equal(now,table[rows,pred]) and np.isfinite(table).all(),'Wrong named output')
            if i in prev:
                old=prev[i]
                fixed_name=table[rows,before]
                for day in ('all',*np.unique(days)):
                    group=days==day if day!='all' else np.ones(len(ids),bool)
                    unknown=group&(y>=cfg['stages'][-1])
                    old_unknown,mid_unknown,new_unknown=[int((unknown&(s>=0)).sum()) for s in (old,fixed_name,now)]
                    for role,sel in [('enrolled',group&(y<prior)),('incoming',group&(y>=prior)&(y<n))]:
                        a,b=weights(y,sel),weights(y,unknown)
                        first,mid,end=[ranking(s,a,b,hit)['auc'] for s in (old,fixed_name,now)]
                        count=lambda test:int((sel&test).sum())
                        out.append(dict(version=i,arm=primary[i],prior=prior,n=n,day=day,role=role,
                            size=count(True),permanent=int(unknown.sum()),changed=count(pred!=before),
                            before_auc=first,fixed_name_auc=mid,after_auc=end,
                            update_pp=100*(mid-first),name_pp=100*(end-mid),total_pp=100*(end-first),
                            before_accept=count(old>=0),fixed_name_accept=count(fixed_name>=0),after_accept=count(now>=0),
                            before_unknown=old_unknown,fixed_name_unknown=mid_unknown,after_unknown=new_unknown,
                            regained=count((old<0)&(now>=0)&hit),direct=count((old>=0)&(now>=0)&hit),
                            blocked=count((now<0)&hit),nominated=count(hit)))
            prev[i]=now
        before,prior=pred,n
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1]),list(map(int,sys.argv[2:]))),allow_nan=False))
