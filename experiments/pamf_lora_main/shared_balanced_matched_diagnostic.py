"""Compare both source-frozen prior runs on the already exposed balanced screen."""

import argparse
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_balanced_prior_gain as balanced
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_gain_subspace_score as scorer
from experiments.pamf_lora_main import shared_inline_prior_gain as inline
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus


RUN = '20261201-phase1-shared-balanced-matched-diagnostic-s2026120187-r01'
MODULE = 'experiments.pamf_lora_main.shared_balanced_matched_diagnostic'
PREDICT_PANEL = replace(balanced.PANEL,run_id=RUN,method='inline_control',comparisons=())
SCORE_PANEL = replace(balanced.PANEL,run_id=RUN,comparisons=('inline_control',))


def checked_runtime(runtime):
    rt = read(runtime)
    if rt.get('run_id') != RUN or Path(rt['run_root']) != Path(rt['project'])/'runs'/RUN:
        raise ValueError('Expected preregistered diagnostic output')
    return rt


def read_original_fit(project, dataset):
    folder = project/'runs'/inline.RUN/'source'/dataset
    row = read(folder/'fit.json')
    if any(row.get(key)!=value for key,value in inline.fixed_proof(dataset).items()):
        raise ValueError('Expected the exact prior inline source-final row')
    return folder, row


@torch.no_grad()
def worker(runtime, dataset, phase):
    rt = checked_runtime(runtime)
    if phase!='predict' or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the registered prediction-only row and GPU')
    numerical_policy()
    project = Path(rt['project'])
    for name in base.ROWS:
        read_original_fit(project,name)
    folder, proof = read_original_fit(project,dataset)
    saved = torch.load(folder/'gain.pt',map_location=DEVICE,weights_only=True)
    if saved['proof']!=proof:
        raise ValueError('Frozen original inline weights do not match the proof')
    packets, ids, reader, prepare, tail, model = inline.bind(rt,dataset)
    model.load_state_dict(saved['weights'],strict=True)
    model.eval().requires_grad_(False)

    def restore(iq):
        return model(tail,*inline.encode(iq,prepare))

    sample = packets[np.asarray(ids[:2])]
    lora_code = Path(rt['release_root'])/'code' if dataset=='lora' and rt.get('fast_lora') else None
    base.predict_on_panel(rt,dataset,PREDICT_PANEL,restore,reader,sample,proof['params'],lora_code=lora_code)


def dispatch(runtime):
    rt = checked_runtime(runtime)
    root = Path(rt['run_root'])
    gpus = rt['gpu_by_dataset']
    if set(gpus)!=set(base.ROWS) or len(set(gpus.values()))!=2 or not set(gpus.values()).issubset(free_gpus()):
        raise ValueError('Expected two available, distinct registered GPUs')
    root.mkdir(exist_ok=False)
    state = dict(run_id=RUN,gpu_by_dataset=gpus,target_truth_read=False)
    try:
        learned._run_workers(runtime,rt['python'],MODULE,root,state,gpus,'predict',tuple(base.ROWS))
        write(root/'state.json',dict(state,status=base.COMPLETE,datasets=list(base.ROWS),views=list(base.VIEWS)),exclusive=False)
    except Exception as err:
        write(root/'state.json',dict(state,status='FAILED',error=str(err)),exclusive=False)
        raise


def combine(root, balanced_root):
    old = scorer.frozen_pair(root,PREDICT_PANEL)
    new = scorer.frozen_pair(balanced_root,balanced.PANEL)
    paired = {}
    for dataset in base.ROWS:
        old_ids, control, _ = old[dataset]
        ids, current, _ = new[dataset]
        if not np.array_equal(ids,old_ids):
            raise ValueError('Both source-final models must use identical ordered physical IDs')
        views = {}
        for view in base.VIEWS:
            if not np.array_equal(control[view][:4],current[view][:4]):
                raise ValueError('Frozen direct/R17/real gain/DURA control rows differ')
            values = np.concatenate((current[view][:4],control[view][-1:],current[view][-1:]),axis=0)
            base.validate_predictions(values,dataset,SCORE_PANEL)
            views[view] = values
        paired[dataset] = ids, views
    return paired


def score(dataset, root, balanced_root, reference, output):
    if output.exists() or os.environ.get('CUDA_VISIBLE_DEVICES') not in ('','-1'):
        raise ValueError('Expected an unused output root and independent score process on CPU')
    ids, values = combine(root,balanced_root)[dataset]
    score_side = scorer.score_lora if dataset=='lora' else scorer.score_wisig
    result = score_side(ids,values,reference,SCORE_PANEL)
    result.update(scope='retrospective same-packet diagnostic of two earlier fixed checkpoints',
                  prior_exposure=True,model_fit_or_selection=False)
    output.mkdir(parents=True,exist_ok=False)
    write(output/'scores.json',result)
    print('BALANCED_MATCHED_DIAGNOSTIC_SCORED',dataset,flush=True)


def publish(repo,output,context,ssh_config,gpu,wisig_gpu):
    parents = (*balanced.PANEL.exclude_wisig_runs,balanced.RUN)
    learned.publish_pipeline(repo,output,context,ssh_config,gpu,RUN,MODULE,parents,
                             wisig_gpu=wisig_gpu,fast_lora=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_subparsers(dest='command',required=True)
    options.add_parser('dispatch').add_argument('runtime',type=Path)
    child = options.add_parser('worker')
    child.add_argument('runtime',type=Path)
    child.add_argument('dataset',choices=tuple(base.ROWS))
    child.add_argument('phase',choices=('predict',))
    launch = options.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        launch.add_argument('--'+name,type=Path,required=True)
    for name in ('gpu','wisig-gpu'):
        launch.add_argument('--'+name,type=int,required=True)
    evaluator = options.add_parser('score')
    evaluator.add_argument('dataset',choices=tuple(base.ROWS))
    for name in ('root','balanced-root','reference','output'):
        evaluator.add_argument('--'+name,type=Path,required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'publish':publish,'score':score}[args.pop('command')](**args)


if __name__=='__main__':
    main()
