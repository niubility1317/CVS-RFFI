import json
from pathlib import Path
import numpy as np

project = Path.cwd()
run = '20261126-phase1-lora-w24-third-prior-s2026112991-r01'
root = project/'runs'/run
release = project/'releases'/f'{run}-release'
read = lambda path: json.loads(path.read_text(encoding='utf-8'))
rt = read(release/'runtime.json')
state = read(root/'state.json')
assert state == dict(status='SOURCE_SCORED', promote=False, arms=['two','three'], steps=1800)
source = Path(rt['source_root'])
contract = read(source/'contract.json')
routes = ('full_native','native_residual_w24_v1')
marks = {route:read(root/route/'source-predictions.json') for route in routes}
for mark in marks.values():
    assert mark['status']=='PREDICTIONS_FROZEN' and mark['source_truth_reads']==mark['target_reads']==0
ids, modes, views = (marks[routes[0]][k] for k in ('physical_ids','modes','views'))
assert len(set(ids))==300 and all((m['physical_ids'],m['modes'],m['views'])==(ids,modes,views) for m in marks.values())
scores = {route:read(root/route/'source-scores.json') for route in routes}
assert all(s['source_truth_last'] and s['target_reads']==0 for s in scores.values())
coords = {}
for route in routes:
    with np.load(root/route/'predictions.npz',allow_pickle=False) as f:
        assert set(f.files)==set(views)
        coords[route] = np.stack([f[view] for view in views])
    assert coords[route].shape==(7,6,300)
with np.load(source/'V_metadata.npz',allow_pickle=False) as f:
    physical = f['ids'].tolist()
    assert physical == contract['role_ids']['V']
    table = {v:i for i,v in enumerate(physical)}
    rows = [table[x] for x in ids]
    truth, rx = f['y'][rows], f['rx_i'][rows]
comparisons = [('three_half',ref) for ref in ('direct','all_half','two_half')]
comparisons += [('two_half','all_half'),('three_full','two_full')]
summary = dict(run=run,commit=rt['code_commit'],state=state,source_scored=True,target_predictions=False,
    fit={a:read(root/a/f'w24_{a}_prior-complete.json') for a in ('two','three')},
    smoke=read(root/'smoke.json'),routes={})
for route in routes:
    hit = coords[route]==truth
    assert {m:hit[:,i].sum(1).tolist() for i,m in enumerate(modes)} == {
        m:[scores[route]['scores'][m]['by_scene'][v] for v in views] for m in modes}
    paired={}
    for candidate, control in comparisons:
        d=hit[:,modes.index(candidate)].astype(np.int8)-hit[:,modes.index(control)]
        units=dict(zip(views,d,strict=True),six_scene=d[1:])
        cells={view:dict(repairs=int((v>0).sum()),harms=int((v<0).sum()),net=int(v.sum()),
                         net_by_rx={str(i):int(v[...,rx==i].sum()) for i in sorted(set(rx))})
               for view,v in units.items()}
        paired[f'{candidate}_vs_{control}']=cells
    summary['routes'][route] = dict(scores=scores[route]['scores'], contrasts=scores[route]['paired_contrasts'], paired=paired)
assert not (root/'formal').exists()
print(json.dumps(summary))
