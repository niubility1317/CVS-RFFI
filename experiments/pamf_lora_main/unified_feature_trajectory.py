"""Guide the native MAP correction by the frozen source classifier's feature displacement."""

import argparse
from dataclasses import replace
from functools import partial
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_gain_subspace_score as blind
from experiments.pamf_lora_main import shared_learned_physical_gain as launch
from experiments.pamf_lora_main import unified_band_crossvalidation as archive
from experiments.pamf_lora_main import unified_classwise_distillation as fitted
from experiments.pamf_lora_main import unified_classwise_formal as previous
from experiments.pamf_lora_main import unified_corrective_map as wave
from experiments.pamf_lora_main import unified_terminal_innovation as dispatching


RUN = '20261202-phase1-unified-feature-trajectory-s2026120201-r01'
MODULE = 'experiments.pamf_lora_main.unified_feature_trajectory'
WEIGHT, DISTANCE_FLOOR = .25, .10
REPAIR_MIN, REPAIR_MAX, RETAIN_MAX = .70, 1.25, .25
PANEL = replace(fitted.PANEL, run_id=RUN, method='clean_feature_direction_map',
                comparisons=('original_raw_protection', 'without_realgain', archive.UNRESTRICTED))


def feature_distances(restored, clean, anchor):
    restored = F.normalize(restored, dim=-1, eps=1.e-6)
    clean = F.normalize(clean.detach(), dim=-1, eps=1.e-6)
    anchor = F.normalize(anchor.detach(), dim=-1, eps=1.e-6)
    direction = clean-anchor
    length = direction.norm(dim=-1)
    unit = direction/length.clamp_min(1.e-6)[:, None]
    move = restored-anchor
    forward = (move*unit).sum(dim=-1)
    outside = (move-forward[:, None]*unit).square().sum(-1)
    repair = outside+(REPAIR_MIN*length-forward).relu().square()+(forward-REPAIR_MAX*length).relu().square()
    keep = outside+(-forward).relu().square()+(forward-RETAIN_MAX*length).relu().square()
    scale = length.clamp_min(DISTANCE_FLOOR).square()
    return repair/scale, keep/scale


def feature_objective(restored, clean, anchor, labels, accepted, baseline, classes):
    repair, keep = feature_distances(restored,clean,anchor)
    repair_risk = fitted.classwise_risk(repair, labels, accepted & (baseline<=0), classes)
    keep_risk = fitted.classwise_risk(keep, labels, accepted & (baseline>0), classes)
    return WEIGHT*(repair_risk+keep_risk)/2


def fixed_proof(dataset, *, commit):
    return dict(fitted.fixed_proof(dataset),run_id=RUN,target_panel_seed=PANEL.seed,steps=previous.STEPS,
                code_commit=commit, feature_objective='normalized source classifier displacement from anchor toward clean',
                feature_weight=WEIGHT,feature_distance_floor=DISTANCE_FLOOR,
                feature_repair_interval=[REPAIR_MIN,REPAIR_MAX],feature_retain_interval=[0.,RETAIN_MAX],
                feature_repair_clean_errors=True, archived_candidate_for_evaluation=previous.RUN)


def runtime_for(path):
    rt = read(path)
    if (rt['run_id']!=RUN or Path(rt['run_root'])!=Path(rt['project'])/'runs'/RUN
            or not rt.get('code_commit')):
        raise ValueError('Expected the registered source feature experiment runtime')
    return rt


def worker(runtime, dataset, phase):
    rt = runtime_for(runtime)
    root = Path(rt['run_root'])
    gpu = read(root/f'{phase}-{dataset}-worker.json')['gpu']
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu):
        raise ValueError('Wrong registered worker CUDA assignment')
    numerical_policy()
    proof = partial(fixed_proof, commit=rt['code_commit'])
    if phase=='fit':
        wave.dualview.fit(rt,dataset,binder=wave.bind,encoder=wave.encode,proof_factory=proof,
                          pair_policy=wave.correctable.pair_policy,decision_objective=fitted.source_decision_loss,
                          feature_objective=feature_objective,steps=previous.STEPS)
    else:
        wave.predict(rt,dataset,panel=PANEL,proof_factory=proof,archive_readouts=archive.archived_classwise)


def dispatch(runtime):
    rt = runtime_for(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    flags = dict(run_id=RUN,target_truth_read=False)
    try:
        dispatching.run_stage(runtime,rt,root,'fit',run_id=RUN,module=MODULE)
        for dataset in base.ROWS:
            wave.check_fields(read(root/'source'/dataset/'fit.json'), fixed_proof(dataset,commit=rt['code_commit']),
                              'Expected both fixed source fits')
        dispatching.run_stage(runtime,rt,root,'predict',run_id=RUN,module=MODULE)
        for dataset in base.ROWS:
            wave.check_fields(read(root/dataset/'frozen.json'),dict(status='PREDICTIONS_FROZEN',dataset=dataset,
                target_truth_read=False,modes=list(base.modes(dataset,PANEL)),views=list(base.VIEWS)),
                'Expected both frozen target matrices')
        previous.replace_state(root/'state.json',dict(flags,status=base.COMPLETE,datasets=list(base.ROWS),
                                                       views=list(base.VIEWS)))
    except Exception as error:
        previous.replace_state(root/'state.json',dict(flags,status='FAILED',error=str(error)))
        raise


def publish(repo, output, context, ssh_config):
    parents = (wave.PARENT,wave.ANCHOR,fitted.RUN,previous.RUN,*PANEL.exclude_wisig_runs)
    launch.publish_pipeline(repo,output,context,ssh_config,previous.GPU_ORDER[0],RUN,MODULE,parents,fast_lora=True)


def score(root,dataset,reference,output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Use a separate CPU scorer for truth')
    ids, values, marker = blind.frozen_pair(root,PANEL)[dataset]
    scorer = blind.score_lora if dataset=='lora' else blind.score_wisig
    result = scorer(ids,values,reference,PANEL)
    result.update(prediction_cost=marker,data_scope='fixed previously exposed classwise development panel')
    output.mkdir(parents=True,exist_ok=False)
    write(output/'scores.json',result)
    print('FEATURE_TRAJECTORY_INDEPENDENT_SCORE_COMPLETE',dataset,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action',required=True)
    sub.add_parser('dispatch').add_argument('runtime',type=Path)
    entry = sub.add_parser('worker')
    entry.add_argument('runtime',type=Path)
    entry.add_argument('dataset',choices=tuple(base.ROWS))
    entry.add_argument('phase',choices=('fit','predict'))
    upload = sub.add_parser('publish')
    for option in ('repo','output','context','ssh-config'):
        upload.add_argument('--'+option,type=Path,required=True)
    evaluate = sub.add_parser('score')
    for option in ('root','reference','output'):
        evaluate.add_argument('--'+option,type=Path,required=True)
    evaluate.add_argument('--dataset',choices=tuple(base.ROWS),required=True)
    args = vars(cli.parse_args())
    {'dispatch':dispatch,'worker':worker,'publish':publish,'score':score}[args.pop('action')](**args)


if __name__=='__main__':
    main()
