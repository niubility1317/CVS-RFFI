"""Local truth-side comparison of auxiliary negatives and disjoint transmitters."""
import csv
from pathlib import Path
import sys

import numpy as np
from .score import ranking, weights
from experiments.pamf_phase2_practical.io import read,require


def load(root):
    summary = read(root/'summary/status.json')
    require(summary['complete'] and summary['predictions']==8 and summary['queries']==1728,
            'Both full registration paths must close before source scoring')
    records = {}
    shared = summary.get('joint_verifier',False) or 'osr' in summary['costs']
    for path in (['paired'] if shared else ['raw','dura']):
        folder = root/('source-'+path)
        marker = read(folder/'blind.json')
        require(marker['path']==path and not marker['truth_read'] and marker['counts']==[288,288,420],
                'Incomplete held scope')
        seen = set()
        for role,count in zip(('known','auxiliary','novel'),marker['counts']):
            with np.load(folder/(role+'.npz'),allow_pickle=False) as a:
                require(set(a.files)=={'ids','scores','arms'} and a['arms'].tolist()==marker['arms']
                    and a['scores'].shape==(count,8 if shared else 16) and len(set(a['ids']))==len(a['ids'])==count
                    and not seen.intersection(a['ids']) and np.isfinite(a['scores']).all(),
                    'Incomplete or overlapping blind source predictions')
                if path=='dura':
                    require(np.array_equal(a['ids'],records['raw',role]['ids']) and
                            np.array_equal(a['arms'],records['raw',role]['arms']),'Paths must be paired')
                seen.update(a['ids'])
                records[path,role] = dict(a)
    return records


def score(root,truth,dest):
    data = load(root)
    first = 'paired' if ('paired','novel') in data else 'raw'
    with np.load(truth,allow_pickle=False) as t:
        require(set(t.files)=={'ids','tx','rx_i','day_i','scenario'},'Wrong held truth')
        pick = (t['rx_i']==8)&(t['day_i']!=1)
        mapping = dict(zip(t['ids'][pick].tolist(),t['tx'][pick].tolist()))
        require(len(mapping)==int(pick.sum())==420 and set(mapping)==set(data[first,'novel']['ids']),
                'Held novel scope mismatch')
    tx = np.array([mapping[i] for i in data[first,'novel']['ids']])
    names,counts = np.unique(tx,return_counts=True)
    require(set(names)=={'19-15','19-16','7-1'} and np.all(counts==140),'Wrong novel roster')
    results = []
    for path in (['paired'] if first=='paired' else ['raw','dura']):
        for i,name in enumerate(data[path,'known']['arms']):
            k,a,n = (data[path,r]['scores'][:,i] for r in ('known','auxiliary','novel'))
            row = dict(path=path,method=name,known_accept=float((k>=0).mean()),
                       auxiliary_reject=float((a<0).mean()),novel_reject=float((n<0).mean()))
            for other,key in [(a,'auxiliary_auc'),(n,'novel_auc')]:
                s = np.r_[k,other]
                y = np.arange(len(s))<len(k)
                row[key] = ranking(s,weights(y,y),weights(y,~y),np.ones(len(s),bool))['auc']
            row.update({'reject_'+t:float((n[tx==t]<0).mean()) for t in names})
            results.append(row)
    with Path(dest).open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=results[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    print('SOURCE_SCORED',len(results))


if __name__=='__main__':
    score(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
