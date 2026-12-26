"""Score-side correction only. Every input prediction is immutable and pre-existing."""
from pathlib import Path
import sys

import numpy as np

from experiments.pamf_phase2_practical.io import read,require,write
from .score import verify_predictions,methods,unknown_changes


def run(config):
    plan = read(config)
    base = Path.cwd().parents[1]/'runs'
    dst = base/plan['run_id']
    cfg = read('configs/osr_quality.json')
    ref = read('configs/osr_fusion.json')
    require(dst.is_dir() and dst.name==Path.cwd().name.removesuffix('-release')
            and cfg['run_id']==plan['input'] and ref['run_id']==cfg['fusion_ref']
            and ref['reference_run']==cfg['reference_run'] and ref['splits']==cfg['splits'],
            'Wrong input or output root')
    root,prior = base/cfg['run_id'],base/ref['run_id']
    ids,current = verify_predictions(root,cfg)
    other_ids,previous = verify_predictions(prior,ref)
    require(np.array_equal(ids,other_ids) and len(ids)==1728,'Nonmatching immutable predictions')
    print('PAIRED_INPUTS_VERIFIED',len(current),len(previous),len(ids),flush=True)
    # No truth access before both full input sets have been verified.
    truth = read(base/cfg['reference_run']/'private/truth.json')
    labels = {r['id']:r['y'] for r in truth['queries']}
    require(len(labels)==len(truth['queries'])==len(ids) and set(labels)==set(ids),'Wrong truth mapping')
    y = np.asarray([labels[i] for i in ids])
    arms,primary = methods(cfg)
    ref_arms,_ = methods(ref)
    pairs = read(root/'summary/pairs.json')
    audit,seen = [],set()
    for row in pairs:
        if not row['control'].startswith('r16_'):
            continue
        path,n,control = row['path'],row['n'],row['control'][4:]
        require((path,n,control) not in seen and row['arm']==primary,'Duplicated or wrong correction row')
        seen.add((path,n,control))
        pred,s = current[path,n]
        old,z = previous[path,n]
        require(np.array_equal(pred,old),'Nomination changed')
        now = s[:,arms.index(primary)]>=0
        then = z[:,ref_arms.index(control)]>=0
        changes = unknown_changes(y<n,now,then)
        u = y>=n
        require(changes['prevented_unknown']==row['prevented_unknown']
                and int((u & now & then).sum())==row['added_unknown'],'Unexpected historical error')
        audit.append(dict(path=path,n=n,control=row['control'],before=int(then[u].sum()),after=int(now[u].sum()),
                          previous_field=row['added_unknown'],**changes))
        row.update(changes)
    require(len(seen)==24 and len(pairs)==136,'Unexpected matrix')
    out = dst/'summary'
    out.mkdir()
    write(out/'pairs.json',pairs)
    write(out/'audit.json',audit)
    print('RECOUNT_COMPLETE',len(pairs),len(audit),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
