import json
from pathlib import Path
import sys

import numpy as np

run='20261127-phase1-lora-w24-paired-view-risk-s2026113007-r01'
parent='20261127-phase1-lora-w24-strong-source-s2026112997-r01'
arms=('mean_view_risk','hard_view_risk')
assert sys.argv[1]==run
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
conditions=(0.,.75)
proofs, smoke={}, {}
for arm,condition in zip(arms,conditions,strict=True):
    slot=root/arm
    proof,check=json_file(slot/'complete.json'),json_file(slot/'smoke.json')
    proofs[arm],smoke[arm]=proof,check
    assert (slot/'model.pt').is_file()
    assert (proof['status'],proof['steps'],proof['seed'],proof['g_parent'],proof['F_trainable'],proof['view_tilt'])==(
            'SOURCE_FROZEN',12000,2026113007,parent,False,condition)
    assert proof['labeled_exposures']==proof['unlabeled_exposures']==96000
    assert all(proof[k]==0 for k in ('U_TX_reads','V_reads','target_reads','practical_reads','trace_reads'))
    assert proof['U_PL_threshold']==.95 and proof['G_trainable']
    assert (proof['views_per_packet'],proof['view_temperature'])==(2,.25)
    assert check['status']=='PASS' and check['gradients']['F']==0
assert proofs[arms[0]]['U_PL_accepted']==proofs[arms[1]]['U_PL_accepted']
assert proofs[arms[0]]['strong_exposures']==proofs[arms[1]]['strong_exposures']
assert 120000<proofs[arms[1]]['strong_exposures']<136000
assert all(p['strong_snr_db']==[-8.0,4.0] and p['G_parameters']==308676 for p in proofs.values())
assert all(min(check['CE_to_G_norm'],check['pseudo_CE_to_G_norm'])>0 for check in smoke.values())
logged={}
for arm in arms:
    rows={}
    for line in (root/f'{arm}-fit.log').read_text(encoding='utf-8',errors='replace').splitlines():
        if line.startswith('W24_JOINT_FIT '):
            _, expected, step, *parts=line.split()
            assert expected==arm and len(parts)==9
            rows[int(step)]=[float(x) for x in parts]
    assert list(rows)==[1,*range(50,12001,50)] and np.isfinite(list(rows.values())).all()
    logged[arm]=rows
same_initial_parts=[1,2,3,4,5,7,8]
np.testing.assert_allclose(np.array(logged[arms[0]][1])[same_initial_parts],np.array(logged[arms[1]][1])[same_initial_parts],rtol=1e-5,atol=1e-6)
trace={}
for arm,rows in logged.items():
    windows={'first_1000':[r for i,r in rows.items() if i<=1000],
             'last_1000':[r for i,r in rows.items() if i>11000]}
    trace[arm]={w:{'labeled_CE':float(np.mean(y,axis=0)[0]),'pseudo_CE':float(np.mean(y,axis=0)[6]),
                    'spectral':float(np.mean(y,axis=0)[3]), 'complex_MSE':float(np.mean(y,axis=0)[4]), 'clean_IQ':float(np.mean(y,axis=0)[5]),'logged_batches':len(y)}
                for w,y in windows.items()}
    for w,y in windows.items():
        trace[arm][w]['labeled_abs_ce_gap']=float(np.mean(y,axis=0)[8])
print(json.dumps(dict(state=state,code_commit=runtime['code_commit'],n_physical=300,views=views,
                      scores=score['scores'],intervals=score['paired_contrasts'],paired=pairs,
                      proof=proofs,groups=groups,smoke=smoke,logged_objective=trace)))
