"""Repeat frozen virtual trials at the same thresholds, comparing paired decision changes."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.pamf_open_ground.synthetic import FRESH, schedule, score_features
from experiments.pamf_open_ground.metrics import unit


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def measure(folder,seed,row,kind):
    original=row=='E50'
    state=folder/('eratio' if original else row)
    label=row+('_open' if kind=='open' else '')
    model=load(state/'freeze.json')
    tau=model['initial_tau'] if original else model['thresholds'][kind]
    ref=load(state/'virtual_scores.json')
    if kind=='open':
        ref=ref['open']
    published=ref['fresh'][str(seed)]['parent' if original else 'student']
    features=np.load(folder/'virtual_diagnostic'/f'{label}_{seed}.npy',allow_pickle=False)
    for name,val in score_features(features,tau,seed).items():
        if abs(val-published[name])>1.e-9:
            raise ValueError(f'Frozen simulator mismatch {row}, {name}')
    z=unit(features.astype(float))
    result=[]
    for a,b,s,k,u in schedule(seed,30):
        centers=unit(z[a,k,:5].mean(1))
        known=z[b,k,5+s]@centers.T
        other=z[b,u,5+s]@centers.T
        best=known.max(1)
        if np.any((known==best[:,None]).sum(1)!=1):
            raise ValueError('Ambiguous nomination needs fractional accounting')
        result.append(np.stack((known.diagonal()==best,best,other.max(1),
                                other.diagonal()==other.max(1)),axis=1))
    match,known,unknown,sibling=np.vstack(result).T
    correct=match.astype(bool)
    accepted=correct&(known>=tau)
    rejected=unknown<tau
    if not (np.isclose(accepted.mean(),published['A']) and np.isclose(rejected.mean(),published['R'])):
        raise ValueError('Wrong registration or membership')
    return dict(tau=tau,correct=correct,A=accepted,R=rejected,known=known,unknown=unknown,
                sibling=sibling.astype(bool))


def compare(row,kind,seed,x,y,ref):
    change=(~x['R'])&y['R']
    return dict(version=row,readout=kind,seed=seed,reference=ref,probes=len(x['A']),
                accepted_correct=int(x['A'].sum()),unknown_rejected=int(x['R'].sum()),
                new_correct=int((x['A']&~y['A']).sum()),lost_correct=int((~x['A']&y['A']).sum()),
                new_false_accept=int(change.sum()),corrected_false_accept=int((x['R']&~y['R']).sum()),
                new_false_accept_to_sibling=int((change&x['sibling']).sum()),
                tau=x['tau'],reference_tau=y['tau'],
                fixed_R=100*(x['unknown']<y['tau']).mean(),
                fixed_A=100*(x['correct']&(x['known']>=y['tau'])).mean(),
                unknown_score_shift=float((x['unknown']-y['unknown']).mean()),
                known_score_shift=float((x['known']-y['known']).mean()))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('original',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    rows=[]
    for sd in FRESH:
        baseline=measure(a.original,sd,'E50','native')
        for name in sorted(load(a.folder/'status.json')['scored']):
            native=measure(a.folder,sd,name,'native')
            rows.append(compare(name,'native',sd,native,baseline,'E50'))
            if 'open' in load(a.folder/name/'freeze.json')['thresholds']:
                opened=measure(a.folder,sd,name,'open')
                rows.append(compare(name,'open',sd,opened,baseline,'E50'))
                rows.append(compare(name,'open',sd,opened,native,'same_E75_native'))
    with a.output.open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
