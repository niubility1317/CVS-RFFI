"""Score-side upper bounds for every correction in [-1,1] to the R67 decision margin."""
from pathlib import Path
import sys
import json
import numpy as np
from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require


def envelope(y,n,pred,base):
    known=y<n
    hit=pred==y
    k,u=weights(y,known),weights(y,~known)
    # Give each individual score the most favorable endpoint. Only export aggregates.
    ideal=base+np.where(known,1.,-1.)
    upper=ranking(ideal,k,u,hit)
    blocked=base < -1.
    forced=base >= 1.
    min_fr=float(k@blocked)
    min_loss=float(k@(hit&blocked))
    min_far=float(u@forced)
    return dict(min_fr=min_fr,min_loss=min_loss,min_far=min_far,
                forced_lost=int((hit&blocked).sum()),forced_false=int((~known&forced).sum()),
                missed_known=int((known&blocked).sum()),known=int(known.sum()),unknown=int((~known).sum()),
                fixed_possible=bool(min_fr<=.10+1.e-12 and min_loss<=.02+1.e-12 and min_far<=.10+1.e-12),
                upper_auroc=upper['auc'],upper_reject=upper['upper_R'])


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['candidate_conditioned'],'Needs completed R88 predictions')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([r['id'] for r in truth['queries']])
    y=np.array([r['y'] for r in truth['queries']])
    masks={'all':np.ones(len(y),bool)}
    for key in ('day','scene'):
        column=np.array([r[key] for r in truth['queries']])
        masks.update({str(v):column==v for v in np.unique(column)})
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(str(r['split'])==sid and r['names'].tolist()==truth['roster'][:n]
                        and np.array_equal(r['ids'],ids) for r in (f,head)) and str(head['arm'])=='neighbor',
                    'Unpaired R88 assignments')
            pred=head['y']
            names=f['arms'].tolist()
            s=f['score']
            require(names[4:6]==['exact_offset','joint_pair'] and (np.abs(s[:,5]-s[:,4])<=1.+1.e-12).all(),
                    'Expected the R96 bounded offset control')
            if names[-1]=='direct_change':
                prefix=cfg['run_id'].rsplit('-r',1)[0]
                for version,target,arm,expected in [(99,7,'linear_link',s[:,4]+s[:,6]),
                                                     (97,6,'marginal_change',s[:,4]+np.tanh(s[:,7]))]:
                    with np.load(runs/(prefix+'-r'+str(version))/'osr'/f'pred-{n}.npz') as ref:
                        require(str(ref['split'])==sid and np.array_equal(ref['ids'],ids)
                                and ref['names'].tolist()==truth['roster'][:n]
                                and ref['arms'][target]==arm and np.allclose(ref['score'][:,target],expected,
                                                                           atol=1.e-10,rtol=1.e-10),
                                'Mismatched prior and standalone estimates')
        for group,m in masks.items():
            if names[-1]=='age_prior':
                require((np.abs(s[:,6:]-s[:,4:5])<=1.+1.e-12).all(),'Unbounded age correction')
                out.append(dict(n=n,subset=group,**envelope(y[m],n,pred[m],s[m,4])))
                continue
            b=s[:,4]
            hit=m&(pred==y)
            unknown=m&(y>=n)
            first=s[:,5]>=0
            locked_hit=hit&(b< -1.)
            locked_unknown=unknown&(b>=1.)
            for arm,v in zip(names[5:],s[:,5:].T,strict=True):
                accept=v>=0
                count=lambda x:int(x.sum())
                out.append(dict(n=n,subset=group,arm=arm,
                    locked_hit=count(locked_hit),restored_hit=count(locked_hit&accept),
                    locked_unknown=count(locked_unknown),restored_unknown=count(locked_unknown&~accept),
                    extra_lost=count(hit&first&~accept),extra_correct=count(hit&~first&accept),
                    extra_false=count(unknown&~first&accept),extra_reject=count(unknown&first&~accept),
                    escaped_hit=count(hit&(b>=1.)&~accept),escaped_unknown=count(unknown&(b< -1.)&accept),
                    unbounded=count(m&(np.abs(v-b)>1.+1.e-12))))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
