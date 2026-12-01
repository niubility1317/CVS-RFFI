"""Independently connect truth after both complete ten-family matrices freeze."""

import argparse
import os
from pathlib import Path
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_cross_channel_screen as screen
from experiments.pamf_lora_main.data import TARGET, label_ids, packet_indices, recording


ARM_MODES = {'candidate':('candidate','direct'), 'dura':('dura',), 'real_gain':('real_gain',)}


def frozen(root, dataset):
    panel = read(root/'panel.json')
    count = screen.COUNTS[dataset]
    if (read(root/'state.json')['status']!='PREDICTIONS_FROZEN' or panel['status']!='FIXED_BEFORE_PREDICTION'
            or panel['dataset']!=dataset or panel['count']!=count or panel['receiver']!=screen.RECEIVERS[dataset]
            or panel['seed']!=screen.SEEDS[dataset]):
        raise ValueError('Expected both complete pre-fixed panels before truth')
    output = {}
    for arm,modes in ARM_MODES.items():
        marker = read(root/f'{arm}-frozen.json')
        if (marker['status'],marker['views'],marker['modes'],marker['count'],marker['target_truth_read'])!=(
                'PREDICTIONS_FROZEN',list(screen.VIEWS),list(modes),count,False):
            raise ValueError('Unfrozen method or cross-channel cell')
        with np.load(root/f'{arm}.npz',allow_pickle=False) as arr:
            if set(arr.files)!=set(modes):
                raise ValueError('Method does not match preregistration')
            for mode in modes:
                pred = arr[mode]
                if (pred.shape!=(len(screen.VIEWS),count) or pred.dtype!=np.int16
                        or ((pred<0)|(pred>=screen.CLASSES[dataset])).any()):
                    raise ValueError('Bad frozen cross-channel classes')
                output[mode] = pred
    return panel,output


def summarize(scores, labels, days, seed):
    count = len(labels)
    hit = {key:value==labels for key,value in scores.items()}
    accuracy = {key:dict(zip(screen.VIEWS,(100*x.mean(1)).tolist(),strict=True)) for key,x in hit.items()}
    aggregate = {key:dict(mean_percent=float(100*x[1:].mean()),
                worst_case=screen.VIEWS[1+int(x[1:].sum(1).argmin())],
                worst_percent=float(100*x[1:].mean(1).min())) for key,x in hit.items()}
    draws = np.random.default_rng(seed+8).integers(0,count,size=(2000,count))
    comparisons = {}
    groups = {'transmitter':labels}
    if days is not None:
        groups['day'] = days
    slices = {k:{str(g):np.flatnonzero(values==g) for g in np.unique(values)} for k,values in groups.items()}
    for ref in (method for method in hit if method!='candidate'):
        delta = hit['candidate'].astype(np.int8)-hit[ref].astype(np.int8)
        quantities = {}
        for case,matrix in zip((*screen.VIEWS,'ten_family_mean'),(*delta[:,None,:],delta[1:]),strict=True):
            span = len(matrix)
            by_packet = matrix.sum(0)
            interval = 100*np.quantile(by_packet[draws].sum(1),(.025,.975))/(span*count)
            quantities[case] = dict(repaired=int((matrix>0).sum()),harmed=int((matrix<0).sum()),
                         net=int(matrix.sum()),difference_pp=float(100*matrix.mean()),
                         ci95_difference_pp=interval.tolist(),
                         groups={key:{g:dict(count=len(idx),net=int(by_packet[idx].sum()),
                                             difference_pp=float(100*by_packet[idx].mean()/span))
                                      for g,idx in groups.items()} for key,groups in slices.items()})
        comparisons[ref] = quantities
    return dict(accuracy_percent=accuracy,disturbed_aggregate=aggregate,paired=comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=tuple(screen.RUNS),required=True)
    for name in ('screen','other-screen','output','project','dataset-root','comparison-screen'):
        p.add_argument('--'+name,type=Path,required=name in ('screen','other-screen','output'))
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or args.output.exists():
        raise ValueError('Expected independent CPU scoring to a fresh output')
    d = args.dataset
    panel,scores = frozen(args.screen,d)
    frozen(args.other_screen,'wisig' if d=='lora' else 'lora')
    if args.comparison_screen is not None:
        previous,comparisons = frozen(args.comparison_screen,d)
        if panel!=previous or any(not np.array_equal(scores[key],comparisons[key]) for key in ('dura','real_gain')):
            raise ValueError('Expected the identical physical panel and recovered controls')
        scores['previous_candidate'] = comparisons['candidate']
    count = panel['count']
    receiver = panel['receiver']
    days = None
    if d=='lora':
        indices = np.asarray(panel['blind_order_indices'],dtype=np.int64)
        if indices.shape!=(count,) or len(np.unique(indices))!=count or ((indices<0)|(indices>=2000)).any():
            raise ValueError('Malformed physical LoRa identity')
        with zipfile.ZipFile(args.dataset_root/'multiple_receiver_test.zip') as archive:
            with recording(archive,f'{receiver}_test.h5',args.output.parent) as capture:
                labels = label_ids(capture,2000)[packet_indices(2000,TARGET.index(receiver))][indices]
    else:
        ids = panel['physical_ids']
        if len(ids)!=count or len(set(ids))!=count:
            raise ValueError('Malformed physical WiSig identity')
        truth = read(args.project/'runs'/'20260927-phase1-baselines-final-clean-satellite-m5-r01'/'data'/'truth.json')
        rows = [truth[key] for key in ids]
        receivers = {str(row['receiver']) for row in rows}
        if len(receivers)!=1:
            raise ValueError('Unexpected multi-receiver check panel')
        receiver = receivers.pop()
        labels = np.asarray([row['label'] for row in rows],dtype=np.int16)
        days = np.asarray([row['day'] for row in rows])
    result = summarize(scores,labels,days,panel['seed'])
    result.update(status='ANALYZED',dataset=d,receiver=receiver,count=count,truth_last=True,
                  historic_full_exposure=True,conditions=list(screen.VIEWS),
                  formal_seven_scene_complete=False)
    write(args.output,result)
    print('INDEPENDENT_CROSS_CHANNEL_SCORE',d,args.output,flush=True)


if __name__=='__main__':
    main()
