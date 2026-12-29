"""Post-score V-only reference condition diagnostic on existing frozen features."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.pamf_open_ground.metrics import evaluate

BASE=ROOT/'automation_reports/CV-SincNet'
GROUND=BASE/'20261230-phase1-pamf-e75-paired-seeds-wisig-m8-r47'/'results/metrics.csv'
FRONT=BASE/'20261229-phase1-pamf-pgt2-paired-wisig-m3-r33/results/metrics.csv'
FIELDS='S auc oscr R A loss ccr10 own95 reject5 top1_all S_floor'.split()


def indexed():
    result={}
    with GROUND.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            result[row['model_seed'],row['method'],row['scene']]=row
    with FRONT.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['mode']=='PGT2' and row['seed']!='mean':
                result[row['seed'],'PGT2',row['scene']]=row
    return result


def read(path):
    with np.load(path,allow_pickle=False) as a:
        z=a['z']
        ids=a['ids']
        if z.shape!=(15,6,20,160) or not np.isfinite(z).all() or len(np.unique(ids))!=1800:
            raise ValueError('Incomplete frozen V excerpt')
        return z,ids


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    lookup=indexed()
    sources=json.loads((args.folder/'sources.json').read_text(encoding='utf-8'))
    result=[]
    for name,origin in sources.items():
        seed,m=name.split('/')
        folder=args.folder/name
        clean,ids=read(folder/'clean.npz')
        original,raw_ids=read(args.folder/seed/'E50/clean.npz')
        if not np.array_equal(ids,raw_ids):
            raise ValueError('Unmatched physical records')
        views=sorted(folder.glob('practical*.npz'))
        if len(views)!=6:
            raise ValueError('Expected six practical views')
        for f in views:
            test,actual=read(f)
            if not np.array_equal(ids,actual):
                raise ValueError('Physical support or query mismatch')
            base=lookup[seed,m,f.stem]
            tau=float(base['threshold'])
            pairs=[('same',test,tau),('clean',clean,tau)]
            if m=='PGT2':
                # Match the unmodified E50 enrollment and its original threshold.
                pairs.append(('raw_clean',original,float(lookup[seed,'E50',f.stem]['threshold'])))
            for condition,support,threshold in pairs:
                z=np.concatenate([support[:,:,:5],test[:,:,5:]],axis=2)
                stats=evaluate(z,threshold,[])
                vals={k:100*stats[k] for k in FIELDS}
                if condition=='same' and any(abs(v-float(base[k]))>1.e-7 for k,v in vals.items()):
                    raise ValueError(f'Published same-scene scores do not match {name} {f.stem}')
                result.append(dict(method=m,seed=seed,scene=f.stem,reference=condition,
                                   threshold=threshold,**vals,source=origin))
        print('SCORED',name,flush=True)
    with args.output.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print('Total',len(result))


if __name__=='__main__':
    main()
