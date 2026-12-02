"""Score phase-coordinate consistency of a frozen half-strength Practical recovery."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.pamf_lora_main import unified_coherent_stage_merge_source as parent
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_phase_cycle import NativePhaseCycle, PHASES, READOUTS
from experiments.pamf_lora_main.unified_practical_stage_tuning import PracticalStageTunedRecovery
from experiments.pamf_lora_main.unified_stage_precision_source import validate_cached
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-phase-cycle-source-s2026122441-r02'
MODULE = 'experiments.pamf_lora_main.unified_phase_cycle_source'
STATUS = 'SOURCE_PRACTICAL_PHASE_CYCLE'
PARENT_COMMIT = 'a54afd942025c148e8fe07dab03127871297e9fc'
CONTROLS = ('full', 'other', 'half_strength_merge', *parent.READOUTS)
MODES = (*parent.MODES, *READOUTS)
STAT_NAMES = ('nominal_rms_ratio', 'consensus_rms_ratio', 'orbit_rms_ratio', 'phase_coherence', 'has_nominal')
base, read, stage, route, lag, GPUS = parent.base, parent.read, parent.stage, parent.route, parent.lag, parent.GPUS


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable phase-cycle source run')
    return rt, project, root


def fixed_contract(code, side):
    return dict(status=f'{STATUS}_FIXED', code_commit=code, dataset=side, source_role='U_s',
                native_smoke=True, source_tx_reads=0, source_v_reads=0, target_reads=0, steps=0, fit_packets=0,
                phases=list(PHASES), phase_batching='original_per_phase',
                parent_commit=PARENT_COMMIT, parent_run=parent.RUN)


@torch.no_grad()
def smoke(rt, project, side, ids, model, teacher):
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    manifest = lag.cache_contract(side, fit_ids, rt['frozen_sources'])
    frames, guidance, _ = lag.load_cache(project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt', manifest, 'cpu')
    width = stage.BATCH[side]
    raw, reference, alternate = (value[:width].cuda() for value in frames[0])
    del frames
    full, aligned, valid = model.relative_edits(raw)
    shifted, rotated, valid_rotated = model.relative_edits(raw * 1j)
    aligned_half, half_valid = model.half_strength.selected(raw)
    torch.testing.assert_close(full, reference, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(aligned[0]/rms(reference), (aligned_half-reference)/rms(reference),
                               rtol=1.e-4, atol=1.e-5)
    torch.testing.assert_close(teacher(reference), guidance[0][0,:width].cuda(), rtol=1.e-5, atol=1.e-5)
    torch.testing.assert_close(rotated.mean(0)/rms(shifted), 1j*aligned.mean(0)/rms(shifted),
                               rtol=1.e-4, atol=1.e-5)
    consensus, matched, stats, replay_valid = model.readouts(raw, reference)
    native = raw if side == 'lora' else pair(raw)
    if not bool(valid & valid_rotated & half_valid & replay_valid):
        raise FloatingPointError('Invalid real native phase-cycle smoke')
    for expected, option in ((consensus, False), (matched, True)):
        output = model(native, matched_nominal=option)
        if output.shape != native.shape or output.dtype != native.dtype:
            raise ValueError('Phase-cycle output differs from the original native contract')
        torch.testing.assert_close(output, expected if side == 'lora' else pair(expected), rtol=1.e-5, atol=1.e-6)
    return raw, reference, alternate, consensus, matched, stats


def setup_replay(model):
    def run(values):
        received, reference, _ = values.unbind(0)
        return model.readouts(received, reference)

    return GraphCache(run, validator=validate_cached)


@torch.no_grad()
def predict(rt, project, folder, side, graph, teacher, controls):
    statistics = []

    def readouts(received, reference, alternate):
        consensus, matched, stats, valid = graph(torch.stack((received, reference, alternate)))
        if not bool(valid):
            raise FloatingPointError('Nonfinite or unequal-dose phase-cycle prediction')
        statistics.append(stats)
        return consensus, matched

    base.predict_cached(rt, project, folder, side, SimpleNamespace(readouts=readouts), teacher, controls,
                       parent.MODES, READOUTS, reference_run=parent.RUN, case_log='PHASE_CYCLE_SOURCE_CASE')
    ids = controls[0]
    measured = torch.cat(statistics).reshape(len(stage.VIEWS), len(ids), len(STAT_NAMES))
    measures = np.asarray(measured.cpu().tolist(), dtype=np.float32)
    with (folder/'phase-edits.npz').open('xb') as stream:
        np.savez(stream, ids=ids, stats=measures)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for native phase-cycle predictions')
    base.numerical_policy()
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    teacher = route.joint.source_teacher(rt, side, differentiable=False)
    anchor = stage.matched.stage.load_anchor(project, side)
    model = NativePhaseCycle(PracticalStageTunedRecovery(fixed, anchor),
                             base.archive.load_half_stage(project, side, fixed, anchor)).cuda().eval()
    graph = setup_replay(model)
    raw, reference, alternate, expected, matched, stats = smoke(rt, project, side, ids, model, teacher)
    actual, actual_matched, actual_stats, valid = graph(torch.stack((raw, reference, alternate)))
    if not bool(valid):
        raise FloatingPointError('Invalid captured phase-cycle smoke')
    for observed, comparison in ((actual, expected), (actual_matched, matched), (actual_stats, stats)):
        torch.testing.assert_close(observed, comparison, rtol=1.e-4, atol=1.e-6)
    print('PHASE_CYCLE_SOURCE_SMOKE', side, 'PASS', flush=True)
    folder = root/side
    base.write(folder/'fit.json', fixed_contract(rt['code_commit'], side))
    origin = project/'runs'/parent.RUN
    if read(origin/'state.json')['status'] != f'{parent.STATUS}_SCORED':
        raise ValueError('Expected complete frozen phase-cycle controls')
    controls = parent.frozen(origin, side, PARENT_COMMIT)
    predict(rt, project, folder, side, graph, teacher, controls)


def frozen(root, side, code):
    folder = root/side
    if read(folder/'fit.json') != fixed_contract(code, side) or not (folder/'phase-edits.npz').is_file():
        raise ValueError('Expected the verified native phase cycle and frozen diagnostic rows')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=0, cases=stage.VIEWS, count=stage.COUNT)


def diagnostics(folder, ids, rx, predictions, truth):
    with np.load(folder/'phase-edits.npz', allow_pickle=False) as artifact:
        stats = artifact['stats']
        if not np.array_equal(artifact['ids'], ids) or stats.shape != (len(stage.VIEWS),len(ids),len(STAT_NAMES)):
            raise ValueError('Phase diagnostic rows differ from the frozen prediction rows')
    if not np.isfinite(stats).all():
        raise FloatingPointError('Invalid phase diagnostics')
    correct = predictions == truth[None,None,:]
    original, half, projected = (correct[:,MODES.index(name)] for name in ('full','half_strength_merge',READOUTS[0]))

    def profile(values):
        medians = np.median(values,axis=0).tolist() if len(values) else [None]*len(STAT_NAMES)
        return dict(count=len(values), medians=dict(zip(STAT_NAMES,medians,strict=True)))

    def cohort(values, baseline, nominal, candidate):
        return dict(all=profile(values), original_harms=profile(values[baseline & ~candidate]),
                    original_repairs=profile(values[~baseline & candidate]),
                    half_strength_harms=profile(values[baseline & ~nominal]),
                    half_harms_reverted=profile(values[baseline & ~nominal & candidate]))

    by_scene = {scene:cohort(stats[i],original[i],half[i],projected[i]) for i,scene in enumerate(stage.VIEWS)}
    by_receiver = {str(key):cohort(stats[-1,mask],original[-1,mask],half[-1,mask],projected[-1,mask])
                   for key in np.unique(rx) for mask in (rx==key,)}
    by_transmitter = {str(key):cohort(stats[-1,mask],original[-1,mask],half[-1,mask],projected[-1,mask])
                      for key in np.unique(truth) for mask in (truth==key,)}
    return dict(by_scene=by_scene, low_urban_by_receiver=by_receiver, low_urban_by_transmitter=by_transmitter,
                packets_without_nominal_direction=(stats[:,:,-1]==0).sum(1).tolist())


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt, project, root, STATUS, frozen, MODES, READOUTS, CONTROLS, diagnostics=diagnostics)


def dispatch(runtime):
    base.dispatch_run(runtime, spec, RUN, MODULE, STATUS, frozen, READOUTS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for item in ('dispatch','worker','score'):
        command = actions.add_parser(item)
        command.add_argument('runtime',type=Path)
        if item == 'worker':
            command.add_argument('side',choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
