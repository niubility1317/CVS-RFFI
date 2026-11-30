"""Truth-last matched score with the current screen's 1000 IDs removed."""
import argparse
import os
from pathlib import Path

import numpy as np

from experiments.cric_dura_comparison.io import read,write
from experiments.pamf_lora_main.dura_real_gain_formal_score import VIEWS,load_vector,summarize,validate_frozen
from experiments.pamf_lora_main.dura_real_gain_inherited_formal import RUN,SCREEN


def score(project,output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Independent CPU scorer required')
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    runs=Path(project)/'runs';candidate=runs/RUN
    dura=runs/'20261128-phase1-wisig-dura-formal-control-s2026114425-r01'
    real=runs/'20261128-phase1-wisig-realgain-formal-control-s2026114417-r01'
    validate_frozen(candidate,168000,'fusion');validate_frozen(dura,168000);validate_frozen(real,168000,'real_gain')
    ids=np.load(candidate/'physical_ids.npy',allow_pickle=False)
    if ids.shape!=(168000,) or len(np.unique(ids))!=168000 or any(not np.array_equal(ids,np.load(p/'physical_ids.npy',allow_pickle=False)) for p in (dura,real)):
        raise ValueError('Physical IDs or control order differ')
    panel=read(runs/SCREEN/'panel.json');screen=read(runs/SCREEN/'screen-frozen.json')
    if (screen['status'],panel['status'],panel['count'],panel['target_truth_read'])!=('PREDICTIONS_FROZEN','FIXED_BEFORE_PREDICTION',1000,False):
        raise ValueError('Expected the fixed screen panel')
    exclude=np.asarray(panel['physical_ids'])
    keep=~np.isin(ids,exclude)
    if len(np.unique(exclude))!=1000 or int(keep.sum())!=167000:raise ValueError('Expected exactly 1000 screen IDs')
    predictions={k:[] for k in ('direct','dura','real_gain','candidate')}
    for view in VIEWS:
        controls=np.load(dura/f'{view}.prediction.npy',allow_pickle=False)
        if controls.shape!=(2,168000) or controls.dtype!=np.int16 or ((controls<0)|(controls>=6)).any():raise ValueError('Invalid DURA control')
        predictions['direct'].append(controls[0,keep]);predictions['dura'].append(controls[1,keep])
        predictions['real_gain'].append(load_vector(real/f'{view}.prediction.npy',168000,6)[keep])
        predictions['candidate'].append(load_vector(candidate/f'{view}.prediction.npy',168000,6)[keep])
    predictions={name:np.stack(values) for name,values in predictions.items()}
    # Connect truth only after both frozen matrices, control arrays and exclusion validate.
    truth=read(runs/'20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json')
    rows=[truth[str(x)] for x in ids[keep]]
    labels=np.asarray([r['label'] for r in rows],dtype=np.int16)
    groups={key:np.asarray([r[key] for r in rows]) for key in ('receiver','label','day')}
    result=summarize(predictions,labels,groups,'Historical full test and development panels exposed; current 1000 screen IDs excluded.')
    result.update(dataset='WiSig',excluded_screen_count=1000,
        dura_identity='fixed WiSig DURA v1 Graph/RR, historical source eligibility unverified')
    write(output,result);print('HOLDOUT_SCORE_COMPLETE',output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();score(a.project,a.output)
