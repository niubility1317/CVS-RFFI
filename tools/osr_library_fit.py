"""Post-score verification of the whole-library fit and the roles of individual centers."""
from pathlib import Path
import sys
import json
import numpy as np
from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['candidate_conditioned'],'Need scored R88 candidates')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days,scenes=[np.array([v[k] for v in truth['queries']]) for k in ('id','y','day','scene')]
    groups={'all':np.ones(len(y),bool)}
    for a in [days,scenes]:
        groups.update({str(v):a==v for v in np.unique(a)})
    rows=np.arange(len(y))
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def load(directory):
            with np.load(directory/f'pred-{n}.npz',allow_pickle=False) as f:
                require(np.array_equal(f['ids'],ids) and str(f['split'])==sid
                        and f['names'].tolist()==truth['roster'][:n],'Mismatched query or enrollment')
                if 'y' in f:
                    require(str(f['arm'])=='neighbor','Unexpected classifier')
                    return f['y']
                return f['predictive'],f['score']
        pred=load(runs/cfg['classifier_ref']/'practical')
        z,sc=load(root/'osr')
        baseline,ref=load(runs/(cfg['run_id'].rsplit('-r',1)[0]+'-r99')/'osr')
        require(np.allclose(z[:,:6],baseline,rtol=1.e-9,atol=1.e-9) and
                np.allclose(sc[:,5],ref[:,-1],rtol=1.e-9,atol=1.e-9) and
                np.array_equal(sc[:,5]>=0,ref[:,-1]>=0),'Changed R99 response or decision')
        centers,fit,a,err=z[:,6:10].transpose(1,0,2)
        nearest=centers.max(1)
        hull=fit[:,0]
        hit=pred==y
        shuffled=cfg['predictive_model']=='named_shuffle'
        if shuffled:
            original,prior=load(runs/(cfg['run_id'].rsplit('-r',1)[0]+'-r111')/'osr')
            require(z.shape[1]==13 and np.allclose(z[:,:10],original,atol=1.e-9,rtol=1.e-9)
                    and np.allclose(sc[:,6],prior[:,7],atol=1.e-9,rtol=1.e-9)
                    and np.array_equal(sc[:,6]>=0,prior[:,7]>=0),'Changed R111 comparison')
            mixed,sd,duals=z[:,10:,0].T
        require(np.isfinite(z).all() and (a>=0.).all() and np.allclose(a.sum(1),1.,atol=1.e-9,rtol=0.)
                and np.all(hull>=nearest-1.e-9) and np.all(fit==hull[:,None]),'Invalid convex fit')
        for group,mask in groups.items():
            k,u=weights(y,mask&(y<n)),weights(y,mask&(y>=n))
            for role,sel in [('known',y<n),('hit',hit),('miss',(y<n)&~hit),('unknown',y>=n)]:
                flag=mask&sel
                w=u if role=='unknown' else k*sel
                w=w/w.sum() if w.sum() else w
                def mean(v):
                    return float(w@v) if flag.any() else None
                def auc(v):
                    return ranking(v,w,u,hit)['auc'] if role!='unknown' and flag.any() else None
                if shuffled:
                    delta=hull-mixed
                    out.append(dict(n=n,subset=group,role=role,count=int(flag.sum()),
                        true_auc=auc(hull),mixed_auc=auc(mixed),delta_auc=auc(delta),
                        true_fit=mean(hull),mixed_fit=mean(mixed),delta=mean(delta),mixed_sd=mean(sd),
                        positive=mean(delta>0),max_gap=float(duals[flag].max()) if flag.any() else None))
                    continue
                out.append(dict(n=n,subset=group,role=role,count=int(flag.sum()),
                    nearest_auc=auc(nearest),hull_auc=auc(hull),gain_auc=auc(hull-nearest),
                    nearest=mean(nearest),hull=mean(hull),gain=mean(hull-nearest),
                    effective_centers=mean(1./(a*a).sum(1)),claimed_weight=mean(a[rows,pred]),
                    true_weight=mean(a[rows,np.minimum(y,n-1)]) if role!='unknown' else None,
                    true_largest=mean(a.argmax(1)==y) if role!='unknown' else None,
                    max_gap=float(err[flag].max()) if flag.any() else None))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
