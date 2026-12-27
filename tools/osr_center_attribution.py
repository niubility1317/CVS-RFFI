"""Score-side attribution of template preferences, per-record offsets and transferred errors."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import rankdata
from experiments.pamf_phase2_practical.io import read,require


def auc(a,b):
    return float((rankdata(np.r_[a,b])[:len(a)].mean()-(len(a)+1)/2)/len(b))


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Complete angular scores required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    days=np.array([v['day'] for v in truth['queries']])
    out=[]
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(root/'osr'/f'state-{n}.npz') as model, \
             np.load(runs/cfg['branch_ref']/'osr'/f'pred-{n}.npz') as old, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(np.array_equal(g['ids'],ids) and g['names'].tolist()==truth['roster'][:n]
                        for g in (f,old,head)),'Mismatched support or query order')
            require(np.array_equal(f['predictive'],old['predictive']) and
                    np.array_equal(f['score'][:,4]>=0,old['score'][:,4]>=0),'Changed blinded evidence')
            hit=head['y']==y
            a=f['predictive'][:,2:].mean(1)
            b=model[f'angle_bias_{n}']
            require(abs(b.sum())<1.e-8,'Unexpected template intercept')
            s=np.column_stack((old['score'][:,7],f['score'][:,5:]))
        for day in ['all',*np.unique(days)]:
            sel=days==day if day!='all' else np.ones(len(y),bool)
            k=np.flatnonzero(sel&(y<n))
            u=np.flatnonzero(sel&(y>=n))
            h=np.flatnonzero(sel&hit)
            top=a.argmax(1)
            orig=np.bincount(top[u],minlength=n).argmax()
            prior=u[top[u]==orig]
            for j,key in enumerate(('angular_joint','template_center','probe_center','double_center')):
                z=a-b if j in (1,3) else a
                z=z-z.mean(1,keepdims=True) if j in (2,3) else z
                win=z.argmax(1)
                val=z.max(1)
                counts=np.bincount(win[u],minlength=n)
                own=z[k,y[k]]
                accepted=s[:,j]>=0
                before=s[:,0]>=0
                out.append(dict(n=n,day=day,arm=key,known=len(k),unknown=len(u),
                    true_top=float((win[k]==y[k]).mean()),true_auc=auc(own,val[u]),
                    standalone_auc=auc(val[k],val[u]),hit_auc=auc(val[h],val[u]),
                    template_sd=float(np.rad2deg(z[u].mean(0).std())),
                    effective_templates=float(1./((counts/len(u))**2).sum()),
                    leader=truth['roster'][counts.argmax()],leader_count=int(counts.max()),
                    previous_leader=truth['roster'][orig],old_count=len(prior),
                    stayed=int((win[prior]==orig).sum()),changed_accepted=int(((win[prior]!=orig)&accepted[prior]).sum()),
                    old_false=int(before[prior].sum()),kept_false=int((before[prior]&accepted[prior]).sum()),
                    prevented=int((before[u]&~accepted[u]).sum()),introduced=int((~before[u]&accepted[u]).sum()),
                    lost=int((before[h]&~accepted[h]).sum()),recovered=int((~before[h]&accepted[h]).sum())))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
