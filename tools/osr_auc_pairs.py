"""Device-paired AUROC uncertainty for already scored WiSig practical comparisons."""
from pathlib import Path
import json
import argparse
import numpy as np
from experiments.pamf_phase2_practical.io import read,require


def device_auc(score,y,n):
    """Rows are known devices, columns are unknown devices. Preserve paired ties."""
    labels=np.unique(y)
    known=[score[y==i] for i in labels if i<n]
    unknown=[np.sort(score[y==i]) for i in labels if i>=n]
    require(len(known)==n and unknown and np.isfinite(score).all(),'Missing population or score')
    return np.array([[.5*(v.searchsorted(x,'left')+v.searchsorted(x,'right')).mean()/len(v)
                      for v in unknown] for x in known])


def bootstrap(matrices,rng,draws=20000):
    k,u=matrices[0].shape
    def weights(size):
        return rng.multinomial(size,np.full(size,1./size),size=draws)/size
    left,right=weights(k),weights(u)
    # Reuse the two resampled device cohorts for every arm at this stage.
    return np.stack([((left@a)*right).sum(axis=1) for a in matrices])


def evaluate(cfg,earlier,control_arm=None):
    runs=Path.cwd().parents[1]/'runs'
    current=cfg['run_id']
    prefix,suffix=current.rsplit('-r',1)
    versions=[*earlier,int(suffix)]
    require(len(versions)>1 and versions==sorted(set(versions)),'Expected ordered paired comparisons')
    sources=[]
    for version in versions:
        root=runs/(prefix+'-r'+str(version))
        status=read(root/'summary/status.json')
        require(status['complete'] and status['classifier_ref']==cfg['classifier_ref']
                and status['costs']['practical']['module']=='R88/neighbor','Need scored R88 practical')
        by_arm={(r['arm'],r['n']):r['auc'] for r in read(root/'summary/metrics.json')
                if r['subset']=='all' and r['path']=='practical'}
        sources.append((root,status['primary'],by_arm))
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([r['id'] for r in truth['queries']])
    y=np.array([r['y'] for r in truth['queries']])
    rng=np.random.default_rng(20261227)
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        names,matrices,controls=[],[],[]
        for j,(root,primary,by_arm) in enumerate(sources):
            with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                require(str(f['split'])==sid and np.array_equal(f['ids'],ids) and
                        f['names'].tolist()==truth['roster'][:n],'Unpaired registration')
                arms=f['arms'].tolist()
                for arm in ([primary] if j<len(sources)-1 else arms):
                    a=device_auc(f['score'][:,arms.index(arm)],y,n)
                    require(abs(a.mean()-by_arm[arm,n])<1.e-10,'Mismatch with independent AUROC')
                    names.append((versions[j],arm))
                    matrices.append(a)
                    controls.append(max(0,j-1))
        if control_arm is not None:
            # Within-run ablation. Keep earlier publications as separately paired historical rows.
            target=names.index((versions[-1],control_arm))
            controls=[target if version==versions[-1] else c
                      for (version,_),c in zip(names,controls,strict=True)]
        sims=bootstrap(matrices,rng)
        for i,((version,arm),base) in enumerate(zip(names,controls,strict=True)):
            lo,hi=np.percentile(sims[i],[2.5,97.5])
            dlo,dhi=np.percentile(sims[i]-sims[base],[2.5,97.5])
            out.append(dict(n=n,version=version,arm=arm,auc=matrices[i].mean(),lo=lo,hi=hi,
                            control_version=names[base][0],control=names[base][1],
                            delta_pp=100*(matrices[i]-matrices[base]).mean(),lo_pp=100*dlo,hi_pp=100*dhi))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('earlier',type=int,nargs='+')
    parser.add_argument('--control-arm')
    args=parser.parse_args()
    print(json.dumps(evaluate(read(args.config),args.earlier,args.control_arm),allow_nan=False))
