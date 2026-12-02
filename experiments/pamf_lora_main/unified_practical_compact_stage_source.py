"""Compare width-reduced native priors using an unchanged source-only fitting recipe."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.pamf_lora_main import unified_practical_two_stage_source as wide
from experiments.pamf_lora_main import unified_refinement_tail_source as direct
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_compact_stage import (
    NativeCompactTwoStageBridge, PRIOR_WIDTHS, amplitude_fusion,
)
from experiments.pamf_lora_main.unified_practical_two_stage import NativeTwoStageBridge
from experiments.pamf_lora_main.unified_stage_precision_source import validate_cached
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261203-phase1-unified-practical-compact-stage-source-s2026123011-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_compact_stage_source'
STATUS = 'SOURCE_PRACTICAL_COMPACT_STAGE'
DIRECT_COMMIT = 'f8bd3426d289ddf9374e1e1d33b6674e2d258dca'
WIDE_COMMIT = '791f117c5049650fd46cbf4ab7bb8aed6b200344'
GPUS = {'lora': 2, 'wisig': 5}
REUSED = ('full', 'other', 'half_strength_merge', 'refinement_full_tail', 'two_stage_guided')
READOUTS = ('compact_posterior', 'wide_amplitude', 'compact_amplitude')
MODES = (*REUSED, *READOUTS)
base, stage, read, write = direct.base, wide.stage, wide.read, wide.write
route, lag, audit = wide.route, direct.lag, direct.audit


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable compact native prior run')
    return rt, project, root


def width_model(model):
    return [module[0].net[0].out_channels for module in model.physical.priors[0].encoder.blocks]


def verify_fit(folder, side, code, *, compact):
    proof = read(folder/'fit.json')
    expected = dict(status=f'{wide.STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code,
        source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=stage.cache.FIT_COUNT,
        seed=wide.SEED, steps=wide.STEPS, backbone_run=route.parent.RUN, backbone_commit=route.PARENT_COMMIT,
        reference=route.CONTROLS[side], teacher_trace_indices=list(wide.TEACHER_STAGES), student_stages=2, cg_steps=4)
    if any(proof.get(k) != v for k,v in expected.items()):
        raise ValueError('Expected the matched source-only two-stage fit')
    if compact:
        identity = read(folder/'compact-architecture.json')
        if identity['widths'] != list(PRIOR_WIDTHS) or identity['parameters'] != proof['trainable_parameters']:
            raise ValueError('Expected the group-narrowed prior fit')
    return proof


def wide_model(project, side, fixed, anchor):
    path = project/'runs'/wide.RUN/side
    proof = verify_fit(path, side, WIDE_COMMIT, compact=False)
    ckpt = torch.load(path/'student.pt', weights_only=True, map_location='cpu')
    if ckpt['proof'] != proof:
        raise ValueError('The wide control weights differ from their source-only proof')
    model = NativeTwoStageBridge(fixed, anchor)
    model.load_state_dict(ckpt['model'], strict=True)
    return model.cuda().eval().requires_grad_(False)


def source_controls(project, side):
    folder_direct, folder_wide = (project/'runs'/entry.RUN for entry in (direct, wide))
    audit.terminal(folder_direct, direct.STATUS)
    audit.terminal(folder_wide, wide.STATUS)
    ref = direct.frozen(folder_direct, side, DIRECT_COMMIT)
    other = wide.frozen(folder_wide, side, WIDE_COMMIT)
    if not all(np.array_equal(x,y) for x,y in zip(ref[:3],other[:3],strict=True)):
        raise ValueError('The two control archives differ in source physical row ordering')
    if not np.array_equal(ref[3][:,direct.MODES.index('full')],other[3][:,wide.MODES.index('full')]):
        raise ValueError('The strong source reference is not identical in the two archives')
    return (*ref[:3], *(np.concatenate((ref[i][:,[direct.MODES.index(n) for n in REUSED[:-1]]],
                      other[i][:,[wide.MODES.index(REUSED[-1])]]), axis=1) for i in (3,4)))


def build_readouts(compact, wider):
    def selected(packed):
        received, reference, _ = packed.unbind(0)
        context, action = compact.prepare(received)
        (_, compressed), compact_ok = compact.restore(context, action)
        (_, dense), dense_ok = wider.restore(context, action)
        dense_edit = amplitude_fusion(reference, dense)
        compressed_edit = amplitude_fusion(reference, compressed)
        valid = compact_ok & dense_ok & dense_edit.isfinite().all() & compressed_edit.isfinite().all()
        return compressed, dense_edit, compressed_edit, valid
    return selected


def source_frames(rt, side, project, ids):
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    contract = lag.cache_contract(side, fit_ids, rt['frozen_sources'])
    if contract['partner'] != list(stage.risk.PARTNER):
        raise ValueError('The cached source-U partner observations use a different schedule')
    frames, _, _ = lag.load_cache(project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt', contract, 'cpu')
    return frames


@torch.no_grad()
def smoke(graph, selected, side, frame, compact):
    batch = stage.BATCH[side]
    raw, reference, alternate = (v[:batch].cuda() for v in frame)
    received = raw if side == 'lora' else pair(raw)
    validate_native_iq(received)
    inputs = torch.stack((raw, reference, alternate))
    eager, optimized = selected(inputs), graph(inputs)
    deployed = compact(received)
    if not bool(eager[-1] & optimized[-1]) or deployed.shape != received.shape or deployed.dtype != received.dtype:
        raise ValueError('The fitted compact prior changed the native layout or produced invalid IQ')
    for x, y in zip(eager[:-1], optimized[:-1], strict=True):
        torch.testing.assert_close(x, y, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(eager[0], deployed if side == 'lora' else complex_iq(deployed), rtol=0, atol=0)
    print('PRACTICAL_COMPACT_STAGE_NATIVE_REPLAY', side, 'PASS', flush=True)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for the compact native prior')
    wide.numerical_policy()
    torch.manual_seed(wide.SEED)
    data, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    model = NativeCompactTwoStageBridge(fixed, anchor).cuda().eval()
    if width_model(model) != list(PRIOR_WIDTHS):
        raise ValueError('Compact prior construction selected the wrong channel widths')
    frames = source_frames(rt, side, project, ids)
    observations = tuple(f.received for f in frames[:2])
    wide.fit(rt, side, data, ids, spawn, fixed, model, teacher, cached_observations=observations)
    folder = root/side
    rival = wide_model(project, side, fixed, anchor)
    write(folder/'compact-architecture.json', dict(widths=width_model(model), wide_widths=width_model(rival),
            initialization='GN4 balanced weight magnitude of the legal R17 second and third prior',
            parameters=read(folder/'fit.json')['trainable_parameters'], wide_commit=WIDE_COMMIT,
            source_observations_cache=lag.CACHE_RUN))
    verify_fit(folder, side, rt['code_commit'], compact=True)
    selected = build_readouts(model, rival)
    graph = GraphCache(selected, validator=validate_cached)
    smoke(graph, selected, side, frames[0], model)
    controls = source_controls(project, side)

    def readouts(received, reference, alternate):
        *result, valid = graph(torch.stack((received, reference, alternate)))
        if not bool(valid):
            raise FloatingPointError('Invalid compact native prior on source V')
        return result

    base.predict_cached(rt, project, folder, side, SimpleNamespace(readouts=readouts), teacher, controls,
                        REUSED, READOUTS, reference_run=wide.RUN, case_log='PRACTICAL_COMPACT_STAGE_CASE')


def frozen(root, side, code):
    verify_fit(root/side, side, code, compact=True)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=wide.STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt, project, root, STATUS, frozen, MODES, READOUTS, REUSED)


def dispatch(runtime):
    base.dispatch_run(runtime, spec, RUN, MODULE, STATUS, frozen, READOUTS, gpus=GPUS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','worker','score'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'score':score}[args.pop('action')](**args)
