"""Aggregate template-risk transfer without touching observations or model selection."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr


def summarize(folder):
    with (folder/'exposure.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    with (folder/'risk_transfer.csv').open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(('n','arm','rho','rho_first','rho_second','day_rank','rho_min','rho_max',
                      'base_false','new_false','old_gain','history_gain','batch_gain',
                      'pseudo_open','pseudo_budget'))
        for n in (6,11,16,26):
            for arm in ('share_event','weighted_event'):
                data=[r for r in rows if r['arm']==arm and int(r['n'])==n]
                a,b=([r for r in data if r['date']==d] for d in sorted({v['date'] for v in data}))
                assert len(a)==n and [r['template'] for r in a]==[r['template'] for r in b]
                col=lambda v,k:np.array([float(z[k]) for z in v])
                risk=col(a,'risk')
                np.testing.assert_array_equal(risk,col(b,'risk'))
                u=col(a,'base_false')
                v=col(b,'base_false')
                rho=lambda x,y:spearmanr(x,y).statistic
                loo=[rho(np.delete(risk,i),np.delete(u+v,i)) for i in range(n)]
                change=[sum(int(z['new_correct'])-int(z['base_correct']) for z in data if z['role']==g)
                        for g in ('old','history','batch')]
                out.writerow((n,arm,rho(risk,u+v),rho(risk,u),rho(risk,v),rho(u,v),min(loo),max(loo),
                             int((u+v).sum()),int(col(data,'new_false').sum()),*change,
                             a[0]['pseudo_open'],a[0]['pseudo_budget']))


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
