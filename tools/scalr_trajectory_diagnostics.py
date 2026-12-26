"""Reproduce the support-only trajectory analysis for the P01 MIX03 K5 development panel."""
from pathlib import Path
import csv
import json
import sys

import numpy as np

from experiments.pamf_phase2_practical.milkr import scalr_admission as aligned
from experiments.pamf_phase2_practical.milkr import scalr_cohort as held
from experiments.pamf_phase2_practical.milkr import scalr_resample as deleted
from experiments.pamf_phase2_practical.milkr import scalr_pressure as pressure
from experiments.pamf_phase2_practical.milkr.scalr_transfer import physical_folds

STAGES = (6,11,16,26)


def inspect(support):
    with np.load(support,allow_pickle=False) as data:
        ids,y = data['ids'],data['y']
        fixed = json.loads(data['fixed'].item())
        f = {k[2:]:data[k] for k in data.files if k.startswith('f_')}
    if len(y)!=130 or not np.array_equal(y,np.repeat(np.arange(26),5)):
        raise ValueError('Expected the 26-class K5 development support state')
    table = {a:[np.empty((n*5,n)) for n in STAGES] for a in ('R13','R23','R24')}
    agreement = np.empty(len(y),bool)
    hit = np.empty(len(y),bool)
    for train,test in physical_folds(y,ids):
        chain,committees = [],[]
        lower = 0
        for j,n in enumerate(STAGES):
            ix = train[(y[train]>=lower)&(y[train]<n)]
            step = held.inner_step(held.subset(f,ix),y[ix],ids[ix],fixed,chain)
            chain.append(step)
            committees.append(deleted.Committee.fit(step))
            rows = test[y[test]<n]
            q = held.subset(f,rows)
            a = step.anchor.evaluate(q,q['z_id'],q['teacher_probs'])
            table['R13'][j][rows] = a['parallel' if j else 'B_R']
            table['R23'][j][rows] = deleted.infer(chain,committees,q)[0]['resample']
            table['R24'][j][rows] = aligned.infer(chain,committees,q)[0]['admission']
            if n==26:
                samples = committees[-1].evaluate(held.loc.blocks(q),step)
                prediction = samples.mean(0).argmax(1)
                agreement[rows] = (samples.argmax(2)==prediction[None]).all(0)
                hit[rows] = prediction==y[rows]
            lower = n
    for label,values in table.items():
        for j in range(1,len(STAGES)):
            cut = STAGES[j-1]
            past = values[j-1].argmax(1)==y[:cut*5]
            trial = values[j]
            truth = y[:len(trial)]
            pred = trial.argmax(1)
            loss = past & (pred[:cut*5]!=y[:cut*5])
            displaced = loss & (pred[:cut*5]>=cut)
            old,added,_ = pressure.opportunities(trial,truth,cut)
            row = dict(path=support.parent.parent.name,rx=support.parent.name,arm=label,
                       registration=STAGES[j],previous_correct=int(past.sum()),
                       previous_lost=int(loss.sum()),displaced=int(displaced.sum()),
                       missed_history=int(old.sum()),missed_arrivals=int(added.sum()),
                       added_correct=int((pred[cut*5:]==truth[cut*5:]).sum()))
            if j==3 and label=='R23':
                row.update(agree=int(agreement.sum()),agree_correct=int(hit[agreement].sum()),
                           split=int((~agreement).sum()),split_correct=int(hit[~agreement].sum()))
            yield row


if __name__=='__main__':
    root,dest = map(Path,sys.argv[1:])
    records = [row for file in sorted(root.glob('S?Q?/*/local-20.npz')) for row in inspect(file)]
    if len(records)!=36:
        raise ValueError('Expected four P01 development units')
    with dest.open('x',encoding='utf8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)
