import json
from pathlib import Path
import sys

import numpy as np

run=sys.argv[1]
parent='20261127-phase1-lora-raw8192-e104-strong-s2026113011-r01'
stage_counts={'20261128-phase1-lora-raw8192-frequency-quadrature-s2026113037-r01':{'frequency_inphase_native':36000,'frequency_quadrature_native':36000}}
budgets=stage_counts[run]
arms=tuple(budgets)
project=Path.cwd()
root, prior=(project/'runs'/n for n in (run,parent))
panel=root/'full_native'

def json_file(path):
    return json.loads(path.read_bytes())

runtime=json_file(project/'releases'/f'{run}-release'/'runtime.json')
state=json_file(root/'state.json')
assert state['status'] in ('SOURCE_SCORED','FORMAL_PREDICTING','PREDICTIONS_FROZEN')
stamp=json_file(panel/'source-predictions.json')
archive_stamp=json_file(prior/'full_native'/'source-predictions.json')
score=json_file(panel/'source-scores.json')
assert stamp['status']=='PREDICTIONS_FROZEN' and not stamp['target_reads'] and not stamp['source_truth_reads']
assert score['status']=='ANALYZED' and score['source_truth_last'] and not score['target_reads']
ids, views, modes=(stamp[key] for key in ('physical_ids','views','modes'))
assert stamp['waveform']['matched_run']==parent and score['n_packets']==len(ids)==len(set(ids))==300
assert archive_stamp['physical_ids']==ids and archive_stamp['views']==views and [*archive_stamp['modes'],*arms]==modes
with np.load(panel/'predictions.npz',allow_pickle=False) as new, np.load(prior/'full_native'/'predictions.npz',allow_pickle=False) as old:
    yhat=np.stack([new[v] for v in views])
    assert all(np.array_equal(yhat[i,:-len(arms)],old[v]) for i,v in enumerate(views))
assert yhat.shape==(7,len(modes),300)
source=Path(runtime['source_root'])
with np.load(source/'V_metadata.npz',allow_pickle=False) as metadata:
    positions={x:i for i,x in enumerate(metadata['ids'].tolist())}
    ix=[positions[x] for x in ids]
    truth, rx=metadata['y'][ix],metadata['rx_i'][ix]
hit=yhat==truth
groups={}
for i,mode in enumerate(modes):
    expected=score['scores'][mode]['by_scene']
    assert hit[:,i].sum(-1).tolist()==[expected[v] for v in views]
    groups[mode]={}
    for dimension, keys in [('rx',rx),('tx',truth)]:
        groups[mode][dimension]=[
            {'group':int(key),'n':int((keys==key).sum()),'six_correct':int(hit[1:,i,keys==key].sum()),
             **dict(zip(views,hit[:,i,keys==key].sum(-1).tolist(),strict=True))}
            for key in np.unique(keys)]
pairs={}
for arm in arms:
    for other in modes:
        if arm==other:
            continue
        d=hit[:,modes.index(arm)].astype(np.int8)-hit[:,modes.index(other)]
        sections={**dict(zip(views,d,strict=True)),'six':d[1:]}
        pairs[f'{arm}_vs_{other}']={
            key:dict(repairs=int((e>0).sum()),harms=int((e<0).sum()),net=int(e.sum()),
                     by_rx=[int(e[...,rx==i].sum()) for i in np.unique(rx)])
            for key,e in sections.items()}
proofs,smoke,logs={},{},{}
for arm,budget in budgets.items():
    slot=root/arm
    p,c=json_file(slot/'complete.json'),json_file(slot/'smoke.json')
    proofs[arm],smoke[arm]=p,c
    task=True
    assert p['status']=='SOURCE_FROZEN' and c['status']=='PASS'
    assert p['raw_length']==c['raw_length']==8192 and p['steps']==budget and c['steps']==1
    assert p['F_reads']==task and not p['F_trainable']
    assert p['unlabeled_exposures']==p['labeled_exposures']==budget*8
    assert all(p[k]==0 and c[k]==0 for k in ('U_TX_reads','V_reads','target_reads','practical_reads','trace_reads'))
    assert (slot/'model.pt').is_file() and c['gradient']>0
    assert p['initialization']==parent and p['frequency_quadrature']==(arm=='frequency_quadrature_native')
    assert c['CE_to_innovation']>0
    if p['frequency_quadrature']:
        assert c['CE_to_quadrature']>0
    if task:
        assert p['U_PL_threshold']==.95 and p['U_PL_accepted']>0 and min(c['CE_to_G'],c['pseudo_CE_to_G'])>0
    logged={}
    for line in (root/f'{arm}-fit.log').read_text(encoding='utf-8',errors='replace').splitlines():
        if line.startswith('LORA_NATIVE_FIT '):
            _, expected, step, *parts=line.split()
            assert expected==arm and len(parts)==8
            logged[int(step)]=[float(x) for x in parts]
    assert list(logged)==[1,*range(50,budget+1,50)] and np.isfinite(list(logged.values())).all()
    logs[arm]={'first':logged[1], 'last':logged[budget],
               'first_1000_mean':np.mean([v for i,v in logged.items() if i<=1000],axis=0).tolist(),
               'last_1000_mean':np.mean([v for i,v in logged.items() if i>budget-1000],axis=0).tolist()}
assert len({p['U_PL_accepted'] for p in proofs.values()})==1
assert len({p['strong_exposures'] for p in proofs.values()})==1
print(json.dumps(dict(state=state,code_commit=runtime['code_commit'],n_physical=300,views=views,
                      scores=score['scores'],intervals=score['paired_contrasts'],paired=pairs,
                      proof=proofs,groups=groups,smoke=smoke,logged_objective=logs)))
