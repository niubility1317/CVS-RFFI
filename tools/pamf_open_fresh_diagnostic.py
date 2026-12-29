"""Compare two pre-existing training thresholds with frozen, analytical test features."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.pamf_open_ground.synthetic import FRESH, score_features
from pamf_virtual_bank_diagnostic import distances


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def evaluate(folder,seed,version):
    is_parent=version=='E50'
    row=folder/('eratio' if is_parent else version)
    state=read(row/'freeze.json')
    published=read(row/'virtual_scores.json')['fresh'][str(seed)]['parent' if is_parent else 'student']
    z=np.load(folder/'virtual_diagnostic'/f'{version}_{seed}.npy',allow_pickle=False)
    fixed=state['initial_tau']
    tau=fixed if is_parent else state['thresholds']['native']
    registered=score_features(z,tau,seed)
    for k in registered:
        if abs(registered[k]-published[k])>1.e-9:
            raise ValueError(f'Unpaired {version} {seed} {k}')
    original=score_features(z,fixed,seed)
    if any(original[k]!=registered[k] for k in ['auc','oscr','closed6','ccr10','sibling_rank']):
        raise ValueError('Threshold-dependent ranking')
    stats=next(r for r in distances(z) if r['view']=='practical')
    return dict(version=version,seed=seed,tau=tau,original_tau=fixed,
                **{k:100*v for k,v in registered.items() if k not in ['episodes','radios']},
                fixed_A=100*original['A'],fixed_R=100*original['R'],
                **{k:v for k,v in stats.items() if k!='view'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--baseline',type=Path,help='R37 directory containing the paired E50 results')
    args=p.parse_args()
    baseline=args.baseline or args.folder
    methods=sorted(read(args.folder/'status.json')['scored'])
    rows=[evaluate(baseline if m=='E50' else args.folder,sd,m) for m in ['E50']+methods for sd in FRESH]
    with args.output.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
