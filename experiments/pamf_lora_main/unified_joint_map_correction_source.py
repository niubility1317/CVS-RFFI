"""Falsify a shared native joint MAP correction on registered Practical source IQ."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_stage_tail_cascade_source as archive
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_crossband_spectral_source import predict_cached
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_joint_map_correction import MAX_RMS_EDIT, NativeJointMapCorrection
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-joint-map-source-s2026122361-r01'
MODULE = 'experiments.pamf_lora_main.unified_joint_map_correction_source'
STATUS = 'SOURCE_PRACTICAL_JOINT_MAP'
SEED = 2026122361
GPUS = {'lora': 0, 'wisig': 1}
READOUTS = ('map_observation', 'map_joint')
recent, lag, stage, route, read, write = archive.recent, archive.lag, archive.stage, archive.route, archive.read, archive.write
MODES = (*recent.MODES, *READOUTS)


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable joint source MAP run')
    return rt, project, root


@torch.no_grad()
def smoke(model, teacher, rt, side, ids):
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    clean, raw, clean_logits, raw_logits = stage.cache.load_fit(rt, side, fit_ids, 'cuda')
    width = stage.BATCH[side]
    clean, raw = clean[:width], raw[:width]
    torch.testing.assert_close(teacher(torch.cat((clean, raw))), torch.cat((clean_logits[:width], raw_logits[:width])),
        rtol=1.e-5, atol=1.e-5)
    native = raw if side == 'lora' else pair(raw)
    reference, alternate, restored, valid = model.native_pair(native)
    deployed = model(native)
    if not bool(valid) or deployed.dtype != native.dtype or deployed.shape != native.shape:
        raise ValueError('Joint MAP changed the reference native IQ layout')
    torch.testing.assert_close(deployed, restored[-1] if side == 'lora' else pair(restored[-1]), rtol=0, atol=0)
    for output, cached_input in zip(restored, model.readouts(raw, reference, alternate), strict=True):
        torch.testing.assert_close(output, cached_input, rtol=1.e-5, atol=1.e-6)
        if not bool(((rms(output-reference) / rms(reference)) <= MAX_RMS_EDIT+1.e-5).all()):
            raise ValueError('Joint MAP exceeded its registered waveform budget')
    print('JOINT_MAP_SOURCE_SMOKE', side, 'PASS', flush=True)
    return {key:float(100. * (rms(output-reference) / rms(reference)).median())
            for key, output in zip(READOUTS, restored, strict=True)}


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for the native joint MAP')
    numerical_policy()
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    teacher = route.joint.source_teacher(rt, side, differentiable=False)
    anchor = stage.matched.stage.load_anchor(project, side)
    model = NativeJointMapCorrection(fixed, anchor).cuda().eval()
    telemetry = smoke(model, teacher, rt, side, ids)
    folder = root/side
    write(folder/'fit.json', dict(status=f'{STATUS}_FIXED', dataset=side, code_commit=rt['code_commit'],
        steps=0, source_role='U_s', fit_packets=0, source_tx_reads=0, source_v_reads=0, target_reads=0,
        reference=route.CONTROLS[side], rms_edit_limit=MAX_RMS_EDIT,
        native_smoke=True, smoke_median_edit_percent=telemetry))
    prior = project/'runs'/recent.RUN
    if read(prior/'state.json')['status'] != f'{recent.STATUS}_SCORED':
        raise ValueError('Expected completed frozen source V reference predictions')
    controls = recent.frozen(prior, side, archive.RECENT_COMMIT)
    predict_cached(rt, project, folder, side, model, teacher, controls, recent.MODES, READOUTS,
        reference_run=recent.RUN, case_log='JOINT_MAP_SOURCE_CASE')


def frozen(root, side, code):
    proof = read(root/side/'fit.json')
    expected = dict(status=f'{STATUS}_FIXED', dataset=side, code_commit=code, steps=0, source_role='U_s',
        fit_packets=0, source_tx_reads=0, source_v_reads=0, target_reads=0, reference=route.CONTROLS[side],
        rms_edit_limit=MAX_RMS_EDIT, native_smoke=True)
    if any(proof.get(key) != value for key,value in expected.items()):
        raise ValueError('Expected the fixed lawful native MAP rule')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=0, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Both blind source prediction matrices must be fixed before CPU truth')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side,(ids,rx,days,predictions,_) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        comparisons = {}
        for index, name in enumerate(READOUTS):
            modes = ('full','other','half_strength_merge',*READOUTS[:index+1])
            columns = [MODES.index(key) for key in modes]
            result = summarize(predictions[:, columns], truth, rx, days, modes, draws=2000, seed=SEED)
            comparisons[name] = dict(scores=result, passes=archive.archive.panel.parent.stage.qualifies(result))
        prior_hits = (predictions[:,[MODES.index(key) for key in ('full','other','half_strength_merge')]] ==
                      truth[None,None,:]).any(1)
        coverage = {'common_miss': (~prior_hits).sum(1).tolist()}
        for name in READOUTS:
            coverage[name] = ((~prior_hits) & (predictions[:,MODES.index(name)] == truth)).sum(1).tolist()
        write(root/side/'source-scores.json',dict(status=f'{STATUS}_SCORED',dataset=side,truth_last=True,
            optimizer_steps=0,target_reads=0,comparisons=comparisons,coverage=coverage,views=list(stage.VIEWS)))


def dispatch(runtime):
    rt,_,root = spec(runtime)
    route.joint.window_screen.run_workers(runtime,run=RUN,module=MODULE,gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root,side,rt['code_commit'])
        atomic(root/'state.json',dict(status=f'{STATUS}_FROZEN',target_reads=0))
        with (root/'score.log').open('x',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'score',str(runtime)], check=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        scores = {side:read(root/side/'source-scores.json') for side in GPUS}
        if any(value['status'] != f'{STATUS}_SCORED' or not value['truth_last'] for value in scores.values()):
            raise ValueError('Missing independent joint MAP source scores')
    except (OSError,ValueError,subprocess.SubprocessError):
        atomic(root/'state.json',dict(status=f'{STATUS}_SCORING_FAILED',target_reads=0))
        raise
    passes = {name:{side:result['comparisons'][name]['passes'] for side,result in scores.items()} for name in READOUTS}
    atomic(root/'state.json',dict(status=f'{STATUS}_SCORED',truth_last=True,optimizer_steps=0,target_reads=0,passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','worker','score'):
        command = commands.add_parser(action)
        command.add_argument('runtime',type=Path)
        if action == 'worker':
            command.add_argument('side',choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
