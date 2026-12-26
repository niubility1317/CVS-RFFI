"""Post-score bound for any entry update that preserves an accepted global intersection."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def rows(runs,cfg):
    root = runs/cfg['run_id']
    status = json.loads((root/'summary/status.json').read_text(encoding='utf8'))
    if not status['complete'] or status['predictions']!=8 or cfg['verifier']!='admission':
        raise ValueError('Requires complete admission evaluation')
    truth = json.loads((runs/cfg['reference_run']/'private/truth.json').read_text(encoding='utf8'))
    lookup = {x['id']:x['y'] for x in truth['queries']}
    decisions = []
    for n,split in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            if not decisions:
                ids,arms = f['ids'],f['arms'].tolist()
                y = np.array([lookup[i] for i in ids])
                if len(ids)!=len(lookup) or len(set(ids))!=len(ids):
                    raise ValueError('Wrong records')
            if not np.array_equal(f['ids'],ids) or f['arms'].tolist()!=arms or str(f['split'])!=split:
                raise ValueError('Different stage inputs')
            decisions.append(f['score']>=0)
    s = np.stack(decisions)
    end = cfg['stages'][-1]
    if arms!=['joint','event_odds','quartet','quartet_event','odds_protect','peak_event','peak_protect','consensus']:
        raise ValueError('Unexpected policy order')
    pair = np.logical_and.accumulate(s[:,:,0]&s[:,:,2],axis=0)
    for ref,methods in [(0,[1]),(2,[3,4,5,6,7])]:
        floor = np.logical_and.accumulate(s[:,:,ref],axis=0)
        for i,n in enumerate(cfg['stages']):
            if any((floor[i]&~s[i,:,j]).any() for j in methods):
                raise ValueError('History containment violated')
            for c,tx in enumerate(truth['roster']):
                mask = y==c
                role = 'original' if c<6 else 'registered' if c<n else 'future' if c<end else 'permanent'
                yield dict(global_rule=arms[ref],n=n,tx=tx,role=role,count=int(mask.sum()),
                           always=int(floor[i,mask].sum()),both_always=int(pair[i,mask].sum()),
                           current=int(s[i,mask,ref].sum()),bound=1.-float(floor[i,mask].mean()))


if __name__=='__main__':
    config = json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
    data = list(rows(Path(sys.argv[2]),config))
    writer = csv.DictWriter(sys.stdout,fieldnames=data[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
