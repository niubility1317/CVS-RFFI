"""Compare a fresh refinement-anchored terminal edit with matched old-direction edits."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.pamf_lora_main import unified_refinement_tail_source as parent
from experiments.pamf_lora_main.unified_recomputed_tail import MATCH_TOLERANCE, RecomputedRefinementTail
from experiments.pamf_lora_main.unified_stage_precision_source import validate_cached
from experiments.pamf_r46_cuda_graph.graph import GraphCache


RUN = '20261202-phase1-unified-practical-recomputed-tail-source-s2026122481-r01'
MODULE = 'experiments.pamf_lora_main.unified_recomputed_tail_source'
STATUS = 'SOURCE_PRACTICAL_RECOMPUTED_TAIL'
PARENT_CODE = 'f8bd3426d289ddf9374e1e1d33b6674e2d258dca'
READOUTS = ('refined_anchor_tail', 'refined_anchor_matched', 'original_anchor_matched')
MODES = (*parent.MODES, *READOUTS)
base, read, stage, route, GPUS = parent.base, parent.read, parent.stage, parent.route, parent.GPUS


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable recomputed-tail source run')
    return rt, project, root


def fixed_contract(code, side):
    return dict(status=f'{STATUS}_FIXED', code_commit=code, dataset=side, source_role='U_s',
        native_smoke=True, source_tx_reads=0, source_v_reads=0, target_reads=0, steps=0, fit_packets=0,
        match_tolerance=MATCH_TOLERANCE, anchors=['refinement','strong'], parent_code=PARENT_CODE)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for native recomputed-tail predictions')
    base.numerical_policy()
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    teacher = route.joint.source_teacher(rt, side, differentiable=False)
    anchor = stage.matched.stage.load_anchor(project, side)
    model = parent.make_model(project, side, fixed, anchor, fusion_type=RecomputedRefinementTail)
    graph = GraphCache(lambda packed: model.fusion.readouts(*packed.unbind(0)), validator=validate_cached)
    parent.smoke(rt, project, side, ids, model, graph, teacher, forward_index=0, case_log='RECOMPUTED_TAIL_SOURCE_SMOKE')
    previous = project/'runs'/parent.RUN
    parent.audit.terminal(previous, parent.STATUS)
    controls = parent.frozen(previous, side, PARENT_CODE)
    folder = root/side
    base.write(folder/'fit.json', fixed_contract(rt['code_commit'], side))
    measures = []

    def readouts(received, reference, alternate):
        recomputed, fresh, old, stats, valid = graph(torch.stack((received, reference, alternate)))
        if not bool(valid):
            raise FloatingPointError('Invalid source terminal coordinate or unmatched RMS edits')
        measures.append(stats)
        return recomputed, fresh, old

    base.predict_cached(rt, project, folder, side, SimpleNamespace(readouts=readouts), teacher, controls,
        parent.MODES, READOUTS, reference_run=parent.RUN, case_log='RECOMPUTED_TAIL_SOURCE_CASE')
    values = torch.cat(measures).reshape(len(stage.VIEWS),len(controls[0]),3)
    quantiles = torch.quantile(values, torch.tensor([.5,.95],device=values.device), dim=1).transpose(0,1).tolist()
    base.write(folder/'dose-diagnostics.json',dict(views=dict(zip(stage.VIEWS,quantiles,strict=True)),
        quantiles=['median','p95'], measures=['recomputed_rms','transported_rms','matched_rms'],
        count=len(controls[0]), target_reads=0))


def frozen(root, side, code):
    folder = root/side
    if read(folder/'fit.json') != fixed_contract(code, side) or not (folder/'dose-diagnostics.json').is_file():
        raise ValueError('Expected frozen recomputed-tail predictions and dose diagnostics')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=0, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt, project, root, STATUS, frozen, MODES, READOUTS, parent.MODES)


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
    {'dispatch':dispatch, 'worker':worker, 'score':score}[args.pop('action')](**args)
