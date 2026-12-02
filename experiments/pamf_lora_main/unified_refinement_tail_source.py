"""Test a common cascade with isolated refinement and local amplitude agreement."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.pamf_lora_main import unified_phase_cycle_source as phase
from experiments.pamf_lora_main import unified_practical_repair_attribution as audit
from experiments.pamf_lora_main import unified_practical_stage_attribution as graft
from experiments.pamf_lora_main import unified_stage_tail_cascade_source as cascade
from experiments.pamf_lora_main.unified_practical_dual_exchange import PracticalDualExchange
from experiments.pamf_lora_main.unified_refinement_tail import RefinementTail, WINDOW
from experiments.pamf_lora_main.unified_stage_precision_source import validate_cached
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-refinement-tail-source-s2026122471-r01'
MODULE = 'experiments.pamf_lora_main.unified_refinement_tail_source'
STATUS = 'SOURCE_PRACTICAL_REFINEMENT_TAIL'
GRAFT_CODE = phase.parent.PARENT_COMMIT
REUSED = ('full', 'other', 'half_strength_merge', 'refinement_only', 'packet_detail_gate', 'stage_tail_cascade')
READOUTS = ('refinement_full_tail', 'refinement_conflict_tail')
MODES = (*REUSED, *READOUTS)
base, read, stage, route, lag, GPUS = phase.base, phase.read, phase.stage, phase.route, phase.lag, phase.GPUS


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable separate-refinement source run')
    return rt, project, root


def make_model(project, side, fixed, anchor, *, fusion_type=RefinementTail):
    source = project/'runs'/graft.RUN
    audit.terminal(source, graft.STATUS)
    folder = source/side
    proof = read(folder/'fit.json')
    expected = dict(status=f'{graft.STATUS}_WEIGHTS_FROZEN', dataset=side, steps=0, code_commit=GRAFT_CODE,
        parent_commit=cascade.archive.MERGE_COMMIT, source_role='U_s', source_tx_reads=0, source_v_reads=0,
        target_reads=0, reference=route.CONTROLS[side], modes=list(graft.GRAFTS))
    if proof != expected:
        raise ValueError('Expected the legal separately substituted refinement weights')
    weights = torch.load(folder/'heads.pt', map_location='cpu', weights_only=True)
    if weights['proof'] != proof:
        raise ValueError('The frozen refinement proof and weights differ')
    components = cascade.load_components(project, side, fixed, anchor)
    refinement = components.stage_branch
    refinement.trainable_stages().load_state_dict(weights['weights']['refinement_only'], strict=True)
    model = PracticalDualExchange(fixed, anchor)
    model.fusion = fusion_type(refinement, components.tail)
    return model.cuda().eval().requires_grad_(False)


@torch.no_grad()
def smoke(rt, project, side, ids, model, graph, teacher, *, forward_index=1, case_log='REFINEMENT_TAIL_SOURCE_SMOKE'):
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    manifest = lag.cache_contract(side, fit_ids, rt['frozen_sources'])
    frames, guide, _ = lag.load_cache(project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt', manifest, 'cpu')
    batch = stage.BATCH[side]
    raw, reference, alternate = (x[:batch].cuda() for x in frames[0])
    native = raw if side == 'lora' else pair(raw)
    original, validity = model.prepare(raw)
    torch.testing.assert_close(original.reference, reference, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(original.alternate, alternate, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(teacher(reference), guide[0][0,:batch].cuda(), rtol=1.e-5, atol=1.e-5)
    ordinary = model.fusion.readouts(*original)
    captured = graph(torch.stack(original))
    if not bool(validity & ordinary[-1] & captured[-1]):
        raise FloatingPointError('Invalid separate-refinement real-weight smoke')
    for value, expected in zip(captured[:-1], ordinary[:-1], strict=True):
        torch.testing.assert_close(value, expected, rtol=1.e-5, atol=1.e-6)
    output = model(native)
    if output.shape != native.shape or output.dtype != native.dtype:
        raise ValueError('The cascade must preserve the registered native layout')
    expected = ordinary[forward_index]
    torch.testing.assert_close(output, expected if side == 'lora' else pair(expected), rtol=1.e-5, atol=1.e-6)
    print(case_log, side, 'PASS', flush=True)


def controls_for(project, side):
    runs = project/'runs'
    audit.terminal(runs/phase.RUN, phase.STATUS)
    audit.terminal(runs/cascade.RUN, cascade.STATUS)
    a = phase.frozen(runs/phase.RUN, side, audit.PHASE_CODE)
    b = cascade.frozen(runs/cascade.RUN, side, audit.CASCADE_CODE)
    if not all(np.array_equal(left, right) for left, right in zip(a[:3], b[:3], strict=True)):
        raise ValueError('The stage and cascade source physical rows differ')
    if any(not np.array_equal(a[3][:,phase.MODES.index(name)],b[3][:,cascade.MODES.index(name)])
           for name in audit.REFERENCES):
        raise ValueError('Archived strong and half-strength decisions must match')
    columns_a = [phase.MODES.index(x) for x in REUSED[:-2]]
    columns_b = [cascade.MODES.index(x) for x in REUSED[-2:]]
    return (*a[:3], *(np.concatenate((a[i][:,columns_a], b[i][:,columns_b]),axis=1) for i in (3,4)))


def fixed_contract(code, side):
    return dict(status=f'{STATUS}_FIXED', code_commit=code, dataset=side, source_role='U_s',
        native_smoke=True, source_tx_reads=0, source_v_reads=0, target_reads=0, steps=0, fit_packets=0,
        local_window=WINDOW, graft_code=GRAFT_CODE, tail_code=cascade.TAIL_COMMIT)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for native refinement-tail predictions')
    base.numerical_policy()
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    teacher = route.joint.source_teacher(rt, side, differentiable=False)
    anchor = stage.matched.stage.load_anchor(project, side)
    model = make_model(project, side, fixed, anchor)
    graph = GraphCache(lambda packed: model.fusion.readouts(*packed.unbind(0)), validator=validate_cached)
    smoke(rt, project, side, ids, model, graph, teacher)
    control = controls_for(project, side)
    folder = root/side
    base.write(folder/'fit.json', fixed_contract(rt['code_commit'], side))
    reductions = []

    def readouts(received, reference, alternate):
        plain, damped, keep, valid = graph(torch.stack((received, reference, alternate)))
        if not bool(valid):
            raise FloatingPointError('Invalid refinement-tail at source prediction')
        reductions.append((1.-keep).mean(-1))
        return plain, damped

    base.predict_cached(rt, project, folder, side, SimpleNamespace(readouts=readouts), teacher, control,
        REUSED, READOUTS, reference_run=phase.RUN, case_log='REFINEMENT_TAIL_SOURCE_CASE')
    values = torch.cat(reductions).reshape(len(stage.VIEWS),len(control[0]))
    stats = torch.quantile(values, torch.tensor([.50,.95,1.],device=values.device), dim=1).transpose(0,1).tolist()
    base.write(folder/'gain-diagnostics.json',dict(views=dict(zip(stage.VIEWS,stats,strict=True)),
        measures=['median_mean_attenuation','p95_mean_attenuation','maximum_mean_attenuation'],
        count=len(control[0]), target_reads=0))


def frozen(root, side, code):
    folder = root/side
    if read(folder/'fit.json') != fixed_contract(code, side) or not (folder/'gain-diagnostics.json').is_file():
        raise ValueError('Expected frozen separate-refinement predictions and gain diagnostics')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=0, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt, project, root, STATUS, frozen, MODES, READOUTS, REUSED)


def dispatch(runtime):
    base.dispatch_run(runtime, spec, RUN, MODULE, STATUS, frozen, READOUTS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[args.pop('action')](**args)
