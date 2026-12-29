"""Use movement and score gap as uncertainty diagnostics at the original R182 operating point."""
import numpy as np
from .scalr_balance_score import auc

from .io import read,require
from .scalr_dual import folder
from .scalr_shared_score import csv_file
from .scalr_transfer_score import score as paired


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
                correct=f['res_paired']==y
                accepted=f['gate_res_paired']>=0
                for key in ('gap','movement','gate_res_paired'):
                    values=f[key]*(-1 if key=='movement' else 1)
                    require(np.isfinite(values).all(),'Invalid uncertainty')
                    rows.append(dict(rx=u['rx'],classes=size,measure=key,
                               known=int(known.sum()),unknown=int((~known).sum()),
                               known_auc=auc(known,values),correct_auc=auc(correct[known],values[known]),
                               accepted_auc=auc(known[accepted],values[accepted])))
    if rows:
        csv_file(root/'results','residual_uncertainty.csv',rows)
