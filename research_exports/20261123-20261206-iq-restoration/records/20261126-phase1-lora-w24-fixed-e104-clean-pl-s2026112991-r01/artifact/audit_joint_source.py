import json
from pathlib import Path
import sys

import numpy as np

project=Path.cwd()
name=sys.argv[1]
assert name in ('20261126-phase1-lora-w24-joint-pamf-s2026112991-r01','20261126-phase1-lora-w24-fixed-e104-clean-pl-s2026112991-r01')
root=project/'runs'/name
runtime=json.loads((project/'releases'/f'{name}-release'/'runtime.json').read_bytes())
state=json.loads((root/'state.json').read_bytes())
assert state['status'] in ('SOURCE_SCORED','FORMAL_PREDICTING','PREDICTIONS_FROZEN')
panel=root/'full_native'
stamp=json.loads((panel/'source-predictions.json').read_bytes())
score=json.loads((panel/'source-scores.json').read_bytes())
assert stamp['status']=='PREDICTIONS_FROZEN' and not stamp['target_reads'] and not stamp['source_truth_reads']
assert score['source_truth_last'] and not score['target_reads'] and score['n_packets']==300
ids,views,modes=(stamp[k] for k in ('physical_ids','views','modes'))
assert len(ids)==len(set(ids))==300
source=Path(runtime['source_root'])
with np.load(source/'V_metadata.npz',allow_pickle=False) as metadata:
    positions={identity:i for i,identity in enumerate(metadata['ids'].tolist())}
    ix=[positions[x] for x in ids]
    truth,rx=metadata['y'][ix],metadata['rx_i'][ix]
with np.load(panel/'predictions.npz',allow_pickle=False) as archive:
    yhat=np.stack([archive[v] for v in views])
assert yhat.shape==(7,len(modes),300)
hit=yhat==truth
groups={}
for i, mode in enumerate(modes):
    groups[mode]={}
    for dimension,keys in [('rx',rx),('tx',truth)]:
        groups[mode][dimension]=[{**dict(zip(views,[int(a.sum()) for a in hit[:,i,keys==idx]],strict=True)),
              'group':int(idx),'n':int((keys==idx).sum()),'six_correct':int(hit[1:,i,keys==idx].sum())}
             for idx in np.unique(keys)]
for i,name_ in enumerate(modes):
    assert hit[:,i].sum(-1).tolist()==[score['scores'][name_]['by_scene'][v] for v in views]
pairs={}
for active in (('fixed_e104_clean_pl',) if name != '20261126-phase1-lora-w24-joint-pamf-s2026112991-r01' else
               ('joint','pamf_only','frozen_pamf_ce','joint_g_fixed_e104','joint_f_parent_g')):
    for other in ('direct','outer_half','unet_parent','joint','pamf_only','frozen_pamf_ce',
                  'joint_g_fixed_e104','joint_f_parent_g'):
        if active==other:
            continue
        d=hit[:,modes.index(active)].astype(np.int8)-hit[:,modes.index(other)]
        sections={**dict(zip(views,d,strict=True)),'six':d[1:]}
        pairs[f'{active}_vs_{other}']={key:dict(repairs=int((e>0).sum()),harms=int((e<0).sum()),
                                     net=int(e.sum()),by_rx=[int(e[...,rx==idx].sum()) for idx in np.unique(rx)])
                                     for key,e in sections.items()}
arms=('fixed_e104_clean_pl',) if name != '20261126-phase1-lora-w24-joint-pamf-s2026112991-r01' else ('pamf_only','frozen_pamf_ce','joint')
proofs={arm:json.loads((root/arm/'complete.json').read_bytes()) for arm in arms}
for arm,proof in proofs.items():
    assert proof['status']=='SOURCE_FROZEN' and proof['steps']==6000
    assert proof['labeled_exposures']==proof['unlabeled_exposures']==96000
    assert all(proof[k]==0 for k in ('U_TX_reads','V_reads','target_reads','practical_reads','trace_reads'))
    assert (proof['G_trainable'],proof['F_trainable'])==(arm!='pamf_only',arm not in ('frozen_pamf_ce','fixed_e104_clean_pl'))
    if arm=='fixed_e104_clean_pl':
        assert proof['U_PL_threshold']==.95 and 0<=proof['U_PL_accepted']<=96000
        assert stamp['waveform']['U_PL_teacher']==proof['U_PL_teacher']
        assert (root/arm/'model.pt').is_file()
        smoke=json.loads((root/arm/'smoke.json').read_bytes())
        assert smoke['status']=='PASS' and smoke['pseudo_CE_to_G_norm']>0 and not smoke['gradients']['F']
        old=root.parent/'20261126-phase1-lora-w24-joint-pamf-s2026112991-r01'
        prior=json.loads((old/'frozen_pamf_ce'/'complete.json').read_bytes())
        for key in ('steps','seed','g_parent','f_parent','L_s','U_s','labeled_exposures','unlabeled_exposures'):
            assert prior[key]==proof[key]
        prior_stamp=json.loads((old/'full_native'/'source-predictions.json').read_bytes())
        assert prior_stamp['physical_ids']==ids and prior_stamp['views']==views and prior_stamp['modes']==modes[:-1]
        with np.load(old/'full_native'/'predictions.npz',allow_pickle=False) as original:
            assert all(np.array_equal(yhat[i,:-1],original[view]) for i,view in enumerate(views))
print(json.dumps(dict(state=state,code_commit=runtime['code_commit'],n_physical=300,views=views,
                      scores=score['scores'],intervals=score.get('paired_contrasts',{}),paired=pairs,proof=proofs,groups=groups)))
