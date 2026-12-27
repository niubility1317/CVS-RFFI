"""Post-score lower bounds on errors shared across frozen zero-threshold named verifiers."""
import sys
import json
from pathlib import Path
import numpy as np
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    prefix,last=cfg['run_id'].rsplit('-r',1)
    versions=range(114,int(last)+1)
    roots={v:runs/(prefix+'-r'+str(v)) for v in versions}
    for root in roots.values():
        status=read(root/'summary/status.json')
        require(status['complete'] and status['classifier_ref']==cfg['classifier_ref'] and
                status['candidate_conditioned'],'Completed named scores with the same head required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days=[np.array([v[k] for v in truth['queries']]) for k in ('id','y','day')]
    names=truth['roster']
    idx=np.arange(len(y))
    previous={}
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def align(v):
            require(v['names'].tolist()==names[:n] and np.array_equal(v['ids'],ids) and
                    str(v['split'])==sid,'Different scored panel')
        with np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            align(head)
            pred=head['y']
            require(str(head['arm'])=='neighbor','R88 required')
        for version,root in roots.items():
            with np.load(root/'osr'/f'pred-{n}.npz') as f, np.load(root/'osr'/f'choices-{n}.npz') as g:
                align(f)
                align(g)
                z=g['claims']
                require(z.shape==(len(y),n,3) and np.isfinite(z).all() and
                        np.array_equal(z[idx,pred],f['score'][:,5:8]) and
                        f['arms'].tolist()[4:6]==['exact_offset','linear_link'],'Name binding mismatch')
                if version==114:
                    ref=f['score'][:,4:6]
                    maximum=np.maximum(z[:,:,0],ref[:,0,None])
                    minimum=np.minimum(z[:,:,0],ref[:,0,None])
                require(np.allclose(ref,f['score'][:,4:6],atol=1.e-9,rtol=1.e-9) and
                        np.array_equal(ref>=0,f['score'][:,4:6]>=0),'Changed frozen controls')
                maximum=np.maximum(maximum,z[:,:,1:].max(2))
                minimum=np.minimum(minimum,z[:,:,1:].min(2))
            if version not in (116,119,int(last)):
                continue
            known=y<n
            hit=pred==y
            denied=maximum[idx,pred]<0
            no_name=maximum.max(1)<0
            true_blocked=maximum[idx,np.minimum(y,n-1)]<0
            allowed=minimum[idx,pred]>=0
            persistent=previous.get(version,np.ones(len(y),bool))&allowed
            previous[version]=persistent
            groups=[('all','all',np.ones(len(y),bool))]
            groups.extend(('day',str(d),days==d) for d in np.unique(days))
            groups.extend(('tx',str(names[t]),y==t) for t in np.unique(y))
            for scope,key,mask in groups:
                count=lambda v:int((mask&v).sum())
                out.append(dict(n=n,last=version,columns=2+2*(version-113),scope=scope,key=key,
                    known=count(known),unknown=count(~known),hit=count(hit),hit_denied=count(hit&denied),
                    known_denied=count(known&denied),known_all_names_denied=count(known&no_name),
                    hit_all_names_denied=count(hit&no_name),true_name_denied=count(known&true_blocked),
                    unknown_accepted=count(~known&allowed),permanent_accepted=count((y>=26)&allowed),
                    consecutive_permanent=count((y>=26)&persistent),
                    unknown_all_names_accepted=count(~known&(minimum.min(1)>=0))))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
