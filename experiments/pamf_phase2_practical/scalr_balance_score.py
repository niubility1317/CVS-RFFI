"""Measure order disagreement, independently of the frozen OSR operating point."""
import numpy as np
from scipy.stats import rankdata

from .io import read,require
from .scalr_dual import folder
from .scalr_shared_score import csv_file
from .scalr_transfer_score import score as paired


def auc(y,x):
    n=int(y.sum())
    m=len(y)-n
    if not n or not m:
        return None
    return float(100*(rankdata(x)[y].sum()-n*(n+1)/2)/(n*m))


def score(cfg,rt,root):
    # paired enforces ALL_PREDICTIONS_FIXED before reading any truth.
    paired(cfg,rt,root)
    rows=[]
    for u in cfg['units']:
        if u['scope']!='open':
            continue
        truth=read(root.parent/cfg['open_source']/'private/truth.json')
        labels={r['id']:r['y'] for r in truth['queries']}
        for n in cfg['sessions']:
            size=6+n
            with np.load(folder(root,u)/f'pred-{n}.npz',allow_pickle=False) as f:
                y=np.asarray([labels[v] for v in f['ids']])
                known=y<size
                correct=f['order_mean']==y
                accepted=f['gate_order_mean']>=0
                for key in ('gap','vote_share','winner_std','gate_order_mean'):
                    values=f[key]*(-1 if key=='winner_std' else 1)
                    require(np.isfinite(values).all(),'Invalid uncertainty')
                    rows.append(dict(rx=u['rx'],classes=size,measure=key,
                               known=int(known.sum()),unknown=int((~known).sum()),
                               known_auc=auc(known,values),correct_auc=auc(correct[known],values[known]),
                               accepted_auc=auc(known[accepted],values[accepted])))
    if rows:
        csv_file(root/'results','order_uncertainty.csv',rows)
