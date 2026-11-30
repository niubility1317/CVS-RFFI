"""Verify two fixed routing rules on disjoint physical source observations."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_inherited_fusion_screen as parent
from experiments.pamf_lora_main.unified_inherited_fusion import UnifiedInheritedFusion, route_iq
from experiments.pamf_restoration.models import complex_iq, pair


MODULE = 'experiments.pamf_lora_main.unified_inherited_routing_screen'
RUN = '20261201-phase1-unified-inherited-routing-source-s2026120181-r01'
SEED = 2026120182
SEVEN_RUN = '20261201-phase1-unified-inherited-routing-seven-source-s2026120191-r01'
SEVEN_SEED = 2026120192
PARENT_COMMIT = '80c0c87dd90fe8cd7e5e8da592b452763a933fc1'
GPUS, BATCH, joint = parent.GPUS, parent.BATCH, parent.joint
MODES = ('winner', 'raw_protection')
READOUTS = ('raw', 'local', 'posterior', 'continuous', *MODES)
CONTROLS = {'lora': 'local', 'wisig': 'posterior'}


def source_run(runtime):
    run = runtime['run_id']
    if run not in (RUN, SEVEN_RUN):
        raise ValueError('Expected a registered routing source panel')
    return run


def seven_views(packets, ids, side, spawn):
    scenes = joint.window_screen.VIEWS[1:]
    parts = (slice(None, len(ids) // 2), slice(len(ids) // 2, None))
    jobs = [(packets[part], ids[part], scene) for scene in scenes for part in parts]
    arrays = joint.window_screen.simulate_batches(jobs, side, spawn)
    return {scene: joint.as_complex(np.concatenate(arrays[2*i:2*i+2]))
            for i, scene in enumerate(scenes)}


def load_model(project, side, device):
    root = project / 'runs' / parent.RUN / side
    proof = read(root / 'fit.json')
    expected = dict(status='SOURCE_FROZEN', dataset=side, code_commit=PARENT_COMMIT,
                    steps=760, fit_source_u=2560, frozen_branches=True, source_tx_reads=0,
                    source_v_reads=0, target_reads=0, recognizer_trained=False)
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError('Expected the source-qualified inherited fusion weights')
    checkpoint = torch.load(root / 'model.pt', weights_only=True, map_location='cpu')
    if checkpoint['proof'] != proof:
        raise ValueError('Inherited model and source proof differ')
    model = UnifiedInheritedFusion()
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def score(model, teacher, inputs, side):
    predictions, routes = {}, {}
    for scene, batch in inputs.items():
        scores, selected = [], []
        for raw in batch.split(BATCH[side]):
            blend, local, posterior, weights = parent.checked_forward(model, raw, side)
            arm = tuple(route_iq(raw, local, posterior, weights, mode) for mode in MODES)
            logits = teacher(torch.cat((raw, local, posterior, blend, *(x[0] for x in arm))))
            if not bool(logits.isfinite().all()):
                raise FloatingPointError('Nonfinite held-out native recognition')
            scores.append(logits.argmax(1).reshape(len(READOUTS), len(raw)).t())
            selected.append(torch.stack(tuple(x[1] for x in arm), dim=1))
        predictions[scene] = torch.cat(scores)
        routes[scene] = {mode: values.bincount(minlength=3).tolist()
                         for mode, values in zip(MODES, torch.cat(selected).unbind(1), strict=True)}
    clean = predictions['clean'][:, 0]
    result = {}
    for name, values in predictions.items():
        hit = values == clean[:, None]
        result[name] = dict(candidates={label: joint.metrics.counts(hit[:, 0], x)
                                        for label, x in zip(READOUTS, hit.unbind(1), strict=True)}, routes=routes[name])
    return result


def source_decision(result):
    comparative = {}
    for mode in MODES:
        differences = {}
        for side, evidence in result.items():
            views = evidence['views']
            def row(scene):
                counts = views[scene]['candidates']
                return counts[mode]['matches'] - counts['raw']['matches']
            eligible = row('clean') >= -2 and row('practical_high') >= 0 and row('practical_low_urban') >= 6
            delta = {name: view['candidates'][mode]['matches'] - view['candidates'][CONTROLS[side]]['matches']
                     for name, view in views.items()}
            differences[side] = dict(eligible=eligible, versus_reference=delta, sum_difference=sum(delta.values()))
        comparative[mode] = differences
    eligible = [mode for mode in MODES if all(row['eligible'] for row in comparative[mode].values())]
    def rank(mode):
        counts = [row['sum_difference'] for row in comparative[mode].values()]
        return min(counts), sum(counts)
    chosen = max(eligible, key=rank, default=None)
    return dict(status='COMPLETE', selected=chosen, source_screen_pass=chosen is not None, comparison=comparative)


@torch.no_grad()
def worker(runtime, side):
    rt = read(runtime)
    run = source_run(rt)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered native routing worker')
    started = time.monotonic()
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, side)
    previous = parent.prior
    excluded = (previous.SEED + 1, parent.SEED + 1)
    seed = SEED
    if run == SEVEN_RUN:
        excluded = (*excluded, SEED)
        seed = SEVEN_SEED
    _, held = previous.stages.previous.partition(np.asarray(ids), followup_seed=seed, excluded_screens=excluded)
    teacher = joint.source_teacher(rt, side)
    model = load_model(Path(rt['project']), side, torch.device('cuda'))
    packets = joint.source_io.packet_arrays(source, held, side)
    clean = joint.source_io.unit_iq(packets)
    sample = clean[:2]
    _, local, posterior, weights = parent.checked_forward(model, sample, side)
    paired = side == 'wisig'
    presented = pair(sample) if paired else sample
    for mode in MODES:
        actual = model(presented, routing=mode)
        if actual.shape != presented.shape or actual.dtype != presented.dtype:
            raise ValueError('Routed output does not match native I/Q')
        raw, _ = route_iq(sample, local, posterior, weights, mode)
        torch.testing.assert_close(complex_iq(actual) if paired else actual, raw, rtol=0, atol=0)
    if not bool(teacher(sample).isfinite().all()):
        raise FloatingPointError('Invalid source classifier smoke')
    print('UNIFIED_INHERITED_ROUTING_REAL_SOURCE_SMOKE', side, 'PASS', flush=True)
    renderer = seven_views if run == SEVEN_RUN else joint.projection.screening_views
    views = {'clean': clean, **renderer(packets, held, side, spawn)}
    prepared = time.monotonic()
    result = score(model, teacher, views, side)
    summary = dict(status='SOURCE_SCREENED', dataset=side, code_commit=rt['code_commit'],
                   parent=parent.RUN, parent_commit=PARENT_COMMIT, source_role='U_s',
                   packets=len(held), source_tx_reads=0, source_v_reads=0, target_reads=0,
                   optimizer_steps=0, sample_seed=seed, preparation_seconds=prepared-started,
                   scoring_seconds=time.monotonic()-prepared, views=result)
    joint.training.write_atomic(Path(rt['run_root']) / side / 'screen.json', summary)
    print('UNIFIED_INHERITED_ROUTING_SOURCE_SCREENED', side, flush=True)


def dispatch(runtime):
    run = source_run(read(runtime))
    root = joint.window_screen.run_workers(runtime, run=run, module=MODULE, gpus=GPUS)
    results = {side: read(root / side / 'screen.json') for side in GPUS}
    expected = joint.window_screen.VIEWS if run == SEVEN_RUN else ('clean', 'practical_high', 'practical_low_urban')
    if any(result['status'] != 'SOURCE_SCREENED' or set(result['views']) != set(expected)
           for result in results.values()):
        raise ValueError('Incomplete native routing validation')
    joint.training.write_atomic(root / 'state.json', source_decision(results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        arg = commands.add_parser(name)
        arg.add_argument('runtime', type=Path)
        if name == 'worker':
            arg.add_argument('side', choices=tuple(GPUS))
    pub = commands.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + name, type=Path, required=True)
    pub.add_argument('--seven', action='store_true')
    opts = vars(parser.parse_args())
    action = opts.pop('action')
    publish = partial(joint.window_screen.publish, run=SEVEN_RUN if opts.pop('seven', False) else RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**opts)
