"""Describe five-shot support reproducibility in frozen Phase1 features, before query inspection."""
import csv
import sys
from pathlib import Path
import numpy as np


def support(x):
    x=x.astype(float)
    x=x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1.e-12)
    mean=x.mean(-2)
    center=mean/np.linalg.norm(mean,axis=-1,keepdims=True).clip(min=1.e-12)
    same=(5*(mean**2).sum(-1)-1)/4
    gram=center@center.transpose(0,2,1)
    rival=gram-np.eye(gram.shape[1])[None,:,:]*2
    nearest=rival.max(-1)
    other=(gram.sum(-1)-1)/(gram.shape[-1]-1)
    return dict(same=same,nearest=nearest,other=other)


def diagnostics(root):
    for folder in sorted(root.glob('audit_*')):
        for p in sorted(folder.glob('*.npz')):
            if p.stem.startswith('after_'):
                continue
            synthetic=p.stem.startswith('before_')
            with np.load(p,allow_pickle=False) as f:
                for key in ('native','head','reference','residual','sig_add'):
                    raw=f[key]
                    grid=raw.reshape(6,36,11,-1) if synthetic else raw.reshape(15,6,len(raw)//90,-1)
                    values=support(grid[:,:,:5])
                    row=dict(seed=folder.name.split('_')[-1],view=p.stem,field=key)
                    for k,x in values.items():
                        row[k]=x.mean()
                        for r in (.1,.5,.9):
                            row[k+str(int(r*100))]=np.quantile(x,r)
                    yield row


if __name__=='__main__':
    rows=list(diagnostics(Path(sys.argv[1])))
    out=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
