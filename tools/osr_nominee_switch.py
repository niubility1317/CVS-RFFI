"""After scoring, separate changes of the R88 nominee from updates to each named region."""
import json
import sys
from pathlib import Path
import numpy as np
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['candidate_conditioned'],'Only after R88 scoring')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days=[np.array([q[key] for q in truth['queries']]) for key in ('id','y','day')]
    rows=np.arange(len(y))
    out=[]
    last=0
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'pred-{n}.npz') as f,np.load(root/'osr'/f'choices-{n}.npz') as g, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(str(head['arm'])=='neighbor' and all(str(v['split'])==sid and np.array_equal(v['ids'],ids)
                    and v['names'].tolist()==truth['roster'][:n] for v in (f,g,head)),'Unpaired predictions')
            p=head['y']
            arms=f['arms'][-3:].tolist()
            table=g['claims']
            score=f['score'][:,-3:]
            require(np.isfinite(table).all() and np.array_equal(table[rows,p],score),'Wrong candidate scores')
        if arms==['linear_link','history_min','both_veto']:
            require((table[:,:,1]<=table[:,:,2]).all() and (table[:,:,2]<=table[:,:,0]).all()
                    and np.array_equal(table[:,last:,0],table[:,last:,2]),'Non-nested historical veto')
            for version,j in [(99,0),(108,1)]:
                ref=runs/(cfg['run_id'].rsplit('-r',1)[0]+f'-r{version}')
                require(read(ref/'summary/status.json')['complete'],'Expected complete paired baseline')
                with np.load(ref/'osr'/f'pred-{n}.npz') as original:
                    require(original['arms'][-1]==arms[j] and np.array_equal(original['ids'],ids)
                            and np.array_equal(original['names'],truth['roster'][:n]) and str(original['split'])==sid
                            and np.allclose(score[:,j],original['score'][:,-1],atol=1.e-9,rtol=1.e-9)
                            and np.array_equal(score[:,j]>=0,original['score'][:,-1]>=0),'Mismatched baseline')
        if last:
            require(arms==previous_arms,'Changed comparison arms')
            same=table[rows,old_p]
            if arms==['linear_link','birth_score','history_min']:
                require(np.allclose(same[:,1],old[:,1],atol=1.e-9,rtol=1.e-9)
                        and (same[:,2]<=old[:,2]+1.e-9).all()
                        and np.array_equal(table[:,last:,0],table[:,last:,2]),'Inconsistent historical claims')
            for day in ['all',*np.unique(days)]:
                base=np.ones(len(y),bool) if day=='all' else days==day
                for role,inds in [('permanent',y>=cfg['stages'][-1]),('past',y<last),('batch',(y>=last)&(y<n))]:
                    for group,where in [('same',p==old_p),('other_old',(p!=old_p)&(p<last)),('new',p>=last)]:
                        mask=base&inds&where
                        count=lambda v:int((mask&v).sum())
                        for j,arm in enumerate(arms):
                            a,b,c=old[:,j]>=0,same[:,j]>=0,score[:,j]>=0
                            out.append(dict(prior=last,n=n,day=day,role=role,group=group,arm=arm,
                                size=count(True),before=count(a),fixed_name=count(b),after=count(c),
                                old_open=count(~a&b),old_close=count(a&~b),
                                opened=count(~a&c),closed=count(a&~c),
                                correct_before=count(a&(old_p==y)),correct_after=count(c&(p==y)),
                                joint=count(~a&c&(p==y)),lost_hit=count((p==y)&~c)))
        last,old_p,old,previous_arms=n,p,score,arms
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
