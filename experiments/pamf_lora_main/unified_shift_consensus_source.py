"""Test sample-grid consensus on the matched practical source matrices."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from experiments.pamf_lora_main import unified_final_receiver_keep_source as parent
from experiments.pamf_lora_main.unified_final_residual_fusion import RMS_LIMIT
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_shift_consensus import NativeShiftConsensus, OFFSET
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-shift-consensus-source-s2026122401-r01'
MODULE = 'experiments.pamf_lora_main.unified_shift_consensus_source'
STATUS = 'SOURCE_PRACTICAL_SHIFT_CONSENSUS'
PARENT_COMMIT = 'ba27e7753ad79ae670aee42e3722e6c6288cf934'
READOUTS = ('shift_mean','shift_guided')
MODES = (*parent.MODES,*READOUTS)
CONTROLS = ('full','other','half_strength_merge',*parent.READOUTS)
base, read, stage, route, lag, GPUS = parent.base, parent.read, parent.stage, parent.route, parent.lag, parent.GPUS


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable sample-grid source run')
    return rt, project, root


@torch.no_grad()
def smoke(rt, project, side, ids, model, teacher):
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    contract = lag.cache_contract(side, fit_ids, rt['frozen_sources'])
    frames, guidance, _ = lag.load_cache(project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt',
                                         contract, 'cpu')
    width = stage.BATCH[side]
    raw, reference, alternate = (value[:width].cuda() for value in frames[0])
    strong, strong_valid = model.strong.selected(raw)
    torch.testing.assert_close(strong, reference, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(teacher(reference), guidance[0][0,:width].cuda(), rtol=1.e-5, atol=1.e-5)
    mean, guided, valid = model.cached_readouts(raw, reference, alternate)
    native = raw if side == 'lora' else pair(raw)
    output = model(native)
    if not bool(valid & strong_valid) or output.shape != native.shape or output.dtype != native.dtype:
        raise ValueError('Expected the complete original-length IQ restoration')
    torch.testing.assert_close(output, guided if side == 'lora' else pair(guided), rtol=1.e-5, atol=1.e-6)
    for wave in (mean, guided):
        if not bool((rms(wave-reference) / rms(reference) <= RMS_LIMIT+1.e-6).all()):
            raise ValueError('Unexpected IQ trust-radius violation in real source smoke')
        torch.testing.assert_close(wave[:,:OFFSET], reference[:,:OFFSET], rtol=0, atol=0)
        torch.testing.assert_close(wave[:,-OFFSET:], reference[:,-OFFSET:], rtol=0, atol=0)
    print('SHIFT_CONSENSUS_SOURCE_SMOKE', side, 'PASS', flush=True)


def fixed_contract(code, side):
    return dict(status=f'{STATUS}_FIXED', code_commit=code, dataset=side, source_role='U_s',
                native_smoke=True, source_tx_reads=0, source_v_reads=0, target_reads=0,
                steps=0, fit_packets=0, offset=OFFSET, rms_limit=RMS_LIMIT, parent_commit=PARENT_COMMIT)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for sample-grid predictions')
    base.numerical_policy()
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed, teacher = route.load_model(project, side, 'cuda'), route.joint.source_teacher(rt, side, differentiable=False)
    anchor = stage.matched.stage.load_anchor(project, side)
    model = NativeShiftConsensus(fixed, anchor).cuda().eval().requires_grad_(False)
    smoke(rt, project, side, ids, model, teacher)
    folder = root/side
    base.write(folder/'fit.json', fixed_contract(rt['code_commit'], side))
    source = project/'runs'/parent.RUN
    if read(source/'state.json')['status'] != f'{parent.STATUS}_SCORED':
        raise ValueError('Expected complete frozen receiver-protection controls')
    controls = parent.frozen(source, side, PARENT_COMMIT)
    base.predict(rt, project, folder, side, model, teacher, controls, parent.MODES, READOUTS,
                 reference_run=parent.RUN, case_log='SHIFT_CONSENSUS_SOURCE_CASE')


def frozen(root, side, code):
    if read(root/side/'fit.json') != fixed_contract(code, side):
        raise ValueError('Expected the fixed sample-grid candidate and real-source checks')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=0, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt, project, root, STATUS, frozen, MODES, READOUTS, CONTROLS)


def dispatch(runtime):
    base.dispatch_run(runtime, spec, RUN, MODULE, STATUS, frozen, READOUTS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','worker','score'):
        command = commands.add_parser(action)
        command.add_argument('runtime', type=Path)
        if action == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
