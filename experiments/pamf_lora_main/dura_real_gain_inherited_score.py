"""Independent CPU-only truth-last scoring of fixed inherited-fusion screens."""
import argparse
from collections import Counter
import math
import os
from pathlib import Path
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.data import TARGET, label_ids, packet_indices, recording
from experiments.pamf_lora_main.dura_real_gain_inherited_screen import COUNT, RX, SELECTION_SEEDS, VIEWS


def frozen(root,dataset):
    root=Path(root);mark=read(root/'screen-frozen.json');panel=read(root/'panel.json')
    if (mark['status'],mark['dataset'],mark['count'],mark['views'],mark['target_truth_read'],mark['target_fitting'])!=(
            'PREDICTIONS_FROZEN',dataset,COUNT,list(VIEWS),False,False):
        raise ValueError('Both screen views must be fixed before truth')
    if (panel['status'],panel['receiver'],panel['seed'])!=('FIXED_BEFORE_PREDICTION',RX[dataset],SELECTION_SEEDS[dataset]):
        raise ValueError('Screen panel differs')
    with np.load(root/'screen.npz',allow_pickle=False) as archive:
        preds={view:archive[view].copy() for view in VIEWS}
    if any(value.shape!=(COUNT,) or value.dtype!=np.int16 for value in preds.values()):
        raise ValueError('Screen predictions are incomplete')
    return panel,preds


def paired(candidate,baseline,labels,seed):
    count=len(labels)
    delta=(candidate==labels).astype(np.int8)-(baseline==labels).astype(np.int8)
    permutation=np.random.default_rng(seed+3).permutation(count)
    halves=[int(delta[x].sum()) for x in np.array_split(permutation,2)]
    draws=np.random.default_rng(seed+8).integers(0,count,size=(2000,count))
    interval=np.quantile(delta[draws].sum(1),(.025,.975))
    net=int(delta.sum())
    return dict(repaired=int((delta>0).sum()),harmed=int((delta<0).sum()),net=net,half_nets=halves,
                difference_pp=100*net/count,ci95_difference_pp=(100*interval/count).tolist(),
                passes=bool(net>=math.ceil(.01*count) and min(halves)>=math.ceil(.003*count)))


def finish(dataset,predictions,labels,*,receiver=None,seed=None):
    count=len(labels)
    seed = SELECTION_SEEDS[dataset] if seed is None else seed
    comparisons = [name for name in predictions if name != 'candidate']
    pairs={name:paired(predictions['candidate'][VIEWS[1]],predictions[name][VIEWS[1]],labels,seed)
           for name in comparisons}
    clean={name:int(((predictions['candidate']['clean']==labels).astype(np.int8)-
                     (predictions[name]['clean']==labels).astype(np.int8)).sum())
           for name in comparisons}
    min_clean=-math.floor(.003*count)
    promote=all(pairs[name]['passes'] and clean[name]>=min_clean for name in ('dura','real_gain'))
    accuracy={name:{v:float(100*(values[v]==labels).mean()) for v in VIEWS} for name,values in predictions.items()}
    return dict(status='TARGET_SCREEN_SCORED',dataset=dataset,receiver=receiver or RX[dataset],count=count,
        truth_last=True,views=list(VIEWS),accuracy_percent=accuracy,low_urban_pairs=pairs,clean_net=clean,
        promote=promote,criterion=f'against dura and real_gain: each half >={math.ceil(.003*count)} and full net >={math.ceil(.01*count)}; clean net >={min_clean}',
        formal_acceptance_complete=False,historic_exposure=True)


def score_lora(args,panel,candidate,*,unit=None,additional=None,summarize=finish,views=VIEWS):
    from experiments.pamf_lora_main.dura_real_gain_formal_score import validate_frozen,load_vector
    base=Path(args.control_root);hist=Path(args.historical_root)
    validate_frozen(base,None,'adapted_r69')
    indices=np.asarray(panel['blind_order_indices'],dtype=np.int64)
    count, receiver = panel['count'], panel['receiver']
    if len(indices)!=count or len(np.unique(indices))!=count or ((indices<0)|(indices>=2000)).any():
        raise ValueError('Invalid preselected LoRa rows')
    found=[]
    for part in sorted(hist.glob('full_native-*')):
        meta=read(part/'complete.json')
        if receiver in meta['receivers']:
            if meta['status']!='PREDICTIONS_FROZEN' or meta['target_truth_read'] or meta['per_receiver']!=2000:
                raise ValueError('Historical control not frozen')
            found.append((part,meta['modes']))
    if len(found)!=1:raise ValueError('Expected one matching historical receiver')
    part,modes=found[0]; predictions={'candidate':candidate,'direct':{},'dura':{},'real_gain':{}}
    with np.load(part/(receiver+'.npz'),allow_pickle=False) as old:
        for v in views:
            matrix=old[v]
            if matrix.shape!=(1,len(modes),2000) or matrix.dtype!=np.int16:raise ValueError('Invalid historical LoRa controls')
            predictions['direct'][v]=matrix[0,modes.index('direct'),indices]
            predictions['real_gain'][v]=matrix[0,modes.index('frequency_inphase_native'),indices]
            predictions['dura'][v]=load_vector(base/'predictions'/f'{receiver}__{v}__adapted_r69.npy',2000,10)[indices]
    if unit is not None:
        predictions['unit_preconditioner'] = unit
    if additional:
        predictions.update(additional)
    # Target truth is opened only after all candidate/control arrays above validate.
    with zipfile.ZipFile(Path(args.dataset_root)/'multiple_receiver_test.zip') as archive:
        with recording(archive,f'{receiver}_test.h5',Path(args.output).parent) as capture:
            labels=label_ids(capture,2000)[packet_indices(2000,TARGET.index(receiver))][indices]
    return summarize('lora',predictions,labels,receiver=panel['receiver'],seed=panel['seed'])


def verified_receiver_rows(rows, expected):
    found = Counter(row['receiver'] for row in rows)
    if set(found) != {expected}:
        raise ValueError(f'The scored physical RX rows differ from the registered receiver {expected}: {dict(found)}')
    return dict(receiver=expected, count=len(rows), dates=dict(Counter(row['day'] for row in rows)))


def score_wisig(args,panel,candidate,*,unit=None,additional=None,summarize=finish,verify_receiver=False,views=VIEWS):
    from experiments.pamf_lora_main.dura_real_gain_formal_score import validate_frozen,load_vector
    runs=Path(args.project)/'runs'
    ref=runs/'20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'
    base=runs/'20261128-phase1-wisig-dura-formal-control-s2026114425-r01'
    real=runs/'20261128-phase1-wisig-realgain-formal-control-s2026114417-r01'
    validate_frozen(base,168000);validate_frozen(real,168000,'real_gain')
    all_ids=np.load(ref/'physical_ids.npy',allow_pickle=False)
    if any(not np.array_equal(all_ids,np.load(p/'physical_ids.npy',allow_pickle=False)) for p in (base,real)):
        raise ValueError('Control physical IDs differ')
    indices=np.asarray(panel['reference_indices'],dtype=np.int64)
    if len(indices)!=panel['count'] or len(np.unique(indices))!=panel['count'] or all_ids[indices].tolist()!=panel['physical_ids']:
        raise ValueError('Invalid preselected WiSig rows')
    predictions={'candidate':candidate,'direct':{},'dura':{},'real_gain':{}}
    for v in views:
        x=np.load(base/(v+'.prediction.npy'),allow_pickle=False)
        if x.shape!=(2,168000) or x.dtype!=np.int16:raise ValueError('Invalid DURA control')
        predictions['direct'][v]=x[0,indices];predictions['dura'][v]=x[1,indices]
        predictions['real_gain'][v]=load_vector(real/(v+'.prediction.npy'),168000,6)[indices]
    if unit is not None:
        predictions['unit_preconditioner'] = unit
    if additional:
        predictions.update(additional)
    # Target truth is opened only after all candidate/control arrays above validate.
    truth=read(runs/'20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json')
    rows = [truth[str(x)] for x in all_ids[indices]]
    verified = verified_receiver_rows(rows, panel['receiver']) if verify_receiver else None
    labels=np.asarray([row['label'] for row in rows],dtype=np.int16)
    result = summarize('wisig',predictions,labels,receiver=panel['receiver'],seed=panel['seed'])
    if verified is not None:
        result['verified_receiver'] = verified
    return result


def main(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Independent CPU-only scorer required')
    if Path(args.output).exists():raise FileExistsError(args.output)
    panel,candidate=frozen(args.screen,args.dataset)
    frozen(args.other_screen,'wisig' if args.dataset=='lora' else 'lora')
    result=score_lora(args,panel,candidate) if args.dataset=='lora' else score_wisig(args,panel,candidate)
    write(Path(args.output),result);print('TARGET_SCREEN_SCORED',args.dataset,args.output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('lora','wisig'),required=True)
    for name in ('screen','other-screen','output'):p.add_argument('--'+name,required=True)
    for name in ('control-root','historical-root','dataset-root','project'):p.add_argument('--'+name)
    main(p.parse_args())
