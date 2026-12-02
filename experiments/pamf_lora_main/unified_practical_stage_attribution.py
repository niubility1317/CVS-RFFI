"""Separate coarse and refinement changes in the frozen Practical stage merge."""

import argparse
import copy
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_parameter_merge_source as merge
from experiments.pamf_lora_main import unified_practical_merge_replication as expanded
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-stage-attribution-source-s2026122091-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_stage_attribution'
STATUS = 'SOURCE_PRACTICAL_STAGE_ATTRIBUTION'
EXPANDED_COMMIT = '995293f6226c6cc950338c222e1278627d53961a'
GRAFTS = ('coarse_only', 'refinement_only')
MODES, DIAGNOSTIC_MODES = (*merge.MODES, *GRAFTS), (*expanded.MODES, *GRAFTS)
GPUS = {'lora': 1, 'wisig': 5}
DIAGNOSTIC_COUNT = {'lora': 844, 'wisig': 1887}
stage, read, write, route = merge.stage, merge.read, merge.write, merge.route
VIEWS, views, validation = expanded.VIEWS, expanded.views, expanded.validation


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered Practical stage attribution run')
    return rt, project, root


def separate_weights(base, half, coarse_layers):
    if base.keys() != half.keys():
        raise ValueError('The two stage layouts must match')
    coarse_keys = {key for key in base if int(key.split('.', 1)[0]) < coarse_layers}
    if not coarse_keys or len(coarse_keys) == len(base):
        raise ValueError('Both stage groups must have selected weights')
    return tuple({key: (half if (key in coarse_keys) == change_coarse else base)[key] for key in base}
                 for change_coarse in (True, False))


def freeze(rt, project, side, folder):
    saved = read(project / 'runs' / merge.RUN / side / 'fit.json')
    expected = dict(status=f'{merge.STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=expanded.MERGE_COMMIT,
                    steps=0, source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                    reference=route.CONTROLS[side], mix=.5, merge_strengths=merge.STRENGTHS,
                    ancestors={name: run for name, run, _, _ in merge.SOURCES})
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ValueError('Expected the lawful Practical half-strength parent')
    reference, half = expanded.models(project, side)
    parent_stages = reference.trainable_stages().state_dict()
    half_stages = half.trainable_stages().state_dict()
    coarse, _ = reference.stage_layers()
    arms, weights = {}, {}
    for name, state in zip(GRAFTS, separate_weights(parent_stages, half_stages, len(coarse)), strict=True):
        model = copy.deepcopy(reference)
        model.trainable_stages().load_state_dict(state, strict=True)
        arms[name] = model.requires_grad_(False)
        weights[name] = {k: v.detach().cpu() for k, v in state.items()}
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, steps=0, code_commit=rt['code_commit'],
                 parent_commit=expanded.MERGE_COMMIT, source_role='U_s', source_tx_reads=0,
                 source_v_reads=0, target_reads=0, reference=saved['reference'], modes=list(GRAFTS))
    with (folder / 'heads.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=weights), stream)
    write(folder / 'fit.json', proof)
    return tuple(model.requires_grad_(False) for model in (reference, half)), arms


@torch.no_grad()
def smoke(rt, side, source_ids, arms, teacher):
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(source_ids))
    clean, raw, clean_logits, raw_logits = stage.cache.load_fit(rt, side, fit_ids, torch.device('cuda'))
    size = stage.FIT_BATCH[side]
    raw = raw[:size]
    actual = teacher(torch.cat((clean[:size], raw)))
    torch.testing.assert_close(actual, torch.cat((clean_logits[:size], raw_logits[:size])), rtol=1.e-5, atol=1.e-5)
    native = raw if side == 'lora' else pair(raw)
    for model in arms:
        restored, valid = model.selected(raw)
        deployed = model(native)
        if not bool(valid) or native.shape != deployed.shape or native.dtype != deployed.dtype:
            raise ValueError('Stage substitution changed the native input/output contract')
        torch.testing.assert_close(deployed if side == 'lora' else complex_iq(deployed), restored, rtol=0, atol=0)
    print('PRACTICAL_STAGE_ATTRIBUTION_SMOKE', side, 'PASS', flush=True)


def earlier_expanded(project, side):
    folder = project / 'runs' / expanded.RUN
    closure = read(folder / 'state.json')
    if closure['status'] != f'{expanded.STATUS}_SCORED' or not closure['truth_last'] or closure['target_reads']:
        raise ValueError('Expected the completed source-only expanded parent')
    ids, receivers, days, predicted = expanded.frozen(project, folder, side, EXPANDED_COMMIT)
    scene, row = np.nonzero(predicted[:, 0] != predicted[:, 1])
    if len(scene) != DIAGNOSTIC_COUNT[side]:
        raise ValueError('Unexpected support for the frozen changed-decision subset')
    return ids, receivers, days, predicted, scene, row


@torch.no_grad()
def classify_chunk(values, side, graph, teacher):
    native = expanded.panel.prior.native_tensor(values).cuda()
    width = stage.BATCH[side]
    result = []
    classes = validation.CLASSES_PER_SIDE[side]
    for batch in native.split(width):
        size = len(batch)
        if size != width:
            batch = torch.cat((batch, batch[:1].expand(width - size, *batch.shape[1:])))
        *waves, valid = graph(batch)
        if not bool(valid):
            raise FloatingPointError('Invalid stage attribution restoration')
        control = expanded.classify(teacher, [w[:size] for w in waves[:2]], size, classes)
        graft = expanded.classify(teacher, [w[:size] for w in waves[2:]], size, classes)
        result.append(np.concatenate((control, graft), axis=0))
    return np.concatenate(result, axis=1).T


def exact_slots(native, arms):
    raw = complex_iq(native) if native.ndim == 3 else native
    waves, valid = zip(*(model.selected(raw) for model in arms), strict=True)
    return (*waves, torch.stack(valid).all())


def replay(rt, project, root, side, arms, teacher, spawn):
    start = time.monotonic()
    expected_ids, _, _, old, scene, row = earlier_expanded(project, side)
    _, (source, metadata, rows) = expanded.prior_and_panel(project, side)
    if not np.array_equal(metadata[1][rows], expected_ids):
        raise ValueError('The replay source observations differ from earlier physical IDs')
    graph = GraphCache(lambda iq: exact_slots(iq, arms), validator=validate_native_iq)
    parent_imports, results = sys.path[:], []
    try:
        sys.path[:] = spawn
        context = multiprocessing.get_context('spawn')
        with context.Pool(4, initializer=views.initialize, initargs=(str(source), side)) as pool:
            for index, view in enumerate(VIEWS):
                selected = row[scene == index]
                if not len(selected):
                    continue
                subrows = rows[selected]
                tasks = ((view, subrows[i:i+64].tolist()) for i in range(0, len(subrows), 64))
                prediction = np.concatenate([classify_chunk(batch, side, graph, teacher)
                                             for batch in pool.imap(views.render_chunk, tasks, chunksize=1)])
                if not np.array_equal(prediction[:, :2], old[index][:, selected].T):
                    mismatch = int(np.any(prediction[:, :2] != old[index][:, selected].T, axis=1).sum())
                    raise ValueError(f'{side} {view} did not replay {mismatch} original paired decisions')
                results.append(prediction)
                print('PRACTICAL_STAGE_ATTRIBUTION_REPLAY', side, view, len(selected), flush=True)
    finally:
        sys.path[:] = parent_imports
    folder = root / side
    with (folder / 'changed-decisions.npz').open('xb') as stream:
        np.savez(stream, scene=scene, row=row, prediction=np.concatenate(results))
    write(folder / 'changed-frozen.json', dict(status=f'{STATUS}_DIAGNOSTIC_FROZEN', dataset=side,
          parent_commit=EXPANDED_COMMIT, code_commit=rt['code_commit'], cases=list(VIEWS),
          modes=list(DIAGNOSTIC_MODES), count=len(scene), source_truth_reads=0, target_reads=0,
          elapsed_seconds=time.monotonic()-start))


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered stage attribution worker GPU')
    numerical_policy()
    _, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    from leo_practical import channel
    spawn.insert(0, str(Path(channel.__file__).resolve().parents[1]))
    controls, arms = freeze(rt, project, side, root / side)
    teacher = route.joint.source_teacher(rt, side)
    smoke(rt, side, ids, (*controls, *arms.values()), teacher)
    stage.predict_v(rt, project, side, controls[0].model, controls[0].anchor, arms, teacher,
                    modes=MODES, cached_modes=merge.MODES, parent_run=merge.RUN,
                    parent_commit=expanded.MERGE_COMMIT, parent_frozen=merge.frozen)
    replay(rt, project, root, side, (*controls, *arms.values()), teacher, spawn)


def frozen(project, root, side, code):
    partial = stage.matched.frozen(root, side, code, cases=VIEWS, modes=MODES, steps=0, count=stage.COUNT)
    folder = root / side
    proof = read(folder / 'changed-frozen.json')
    expected = dict(status=f'{STATUS}_DIAGNOSTIC_FROZEN', dataset=side, parent_commit=EXPANDED_COMMIT,
        code_commit=code, cases=list(VIEWS), modes=list(DIAGNOSTIC_MODES), count=DIAGNOSTIC_COUNT[side],
        source_truth_reads=0, target_reads=0)
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError('Missing frozen Practical attribution evidence')
    ids, rx, days, before, scene, row = earlier_expanded(project, side)
    with np.load(folder / 'changed-decisions.npz', allow_pickle=False) as result:
        values = result['prediction']
        if (not np.array_equal(result['scene'], scene) or not np.array_equal(result['row'], row)
                or values.shape != (len(scene), len(DIAGNOSTIC_MODES)) or values.dtype != np.int16
                or values.min() < 0 or values.max() >= validation.CLASSES_PER_SIDE[side]
                or not np.array_equal(values[:, :2], before[scene, :, row])):
            raise ValueError('Invalid subset or incomplete matching stage attribution')
    return partial, (ids, rx, days, scene, row, values)


def paired_attribution(predictions, labels):
    ref, half, coarse, refinement = (predictions == labels[:, None]).T
    harmed, repaired = ref & ~half, ~ref & half
    both_wrong = ~ref & ~half

    def cases(selected):
        return {name: int((condition & selected).sum()) for name, condition in (
            ('coarse_only_correct', coarse & ~refinement), ('refinement_only_correct', ~coarse & refinement),
            ('both_correct', coarse & refinement), ('neither_correct', ~coarse & ~refinement))}

    return dict(cells=len(labels), original_harmed=cases(harmed), original_repaired=cases(repaired),
                originally_both_wrong=cases(both_wrong))


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Both frozen datasets must precede independent CPU truth')
    complete = {side: frozen(project, root, side, rt['code_commit']) for side in GPUS}
    for side, (small, changed) in complete.items():
        ids, rx, days, decisions, errors = small
        truth = validation.source_truth(project, side, ids, rx)
        small_scores = {}
        for name in GRAFTS:
            modes = (*expanded.MODES, name)
            idx = [MODES.index(mode) for mode in modes]
            values = summarize(decisions[:, idx], truth, rx, days, modes, draws=2000, seed=stage.matched.SEED)
            small_scores[name] = dict(scores=values, meets_source_threshold=expanded.panel.parent.stage.qualifies(values))
        ids, rx, _, scene, row, predictions = changed
        labels = validation.source_truth(project, side, ids, rx)[row]

        def take(mask):
            return paired_attribution(predictions[mask], labels[mask])

        region = scene > 0
        changed_scores = dict(six_scene=take(region), by_scene={v:take(scene == i) for i, v in enumerate(VIEWS)},
            six_scene_by_transmitter={str(label):take(region & (labels == label)) for label in np.unique(labels)},
            low_urban_by_transmitter={str(label):take((scene == len(VIEWS)-1) & (labels == label))
                                      for label in np.unique(labels)})
        cases = stage.matched.report_cases(decisions, truth, errors, modes=MODES, cases=VIEWS)
        write(root / side / 'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
              target_reads=0, small=small_scores, cases=cases, changed_subset_only=changed_scores))


def dispatch(runtime):
    rt, project, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(project, root, side, rt['code_commit'])
        atomic(root / 'state.json', dict(status=f'{STATUS}_FROZEN', target_reads=0))
        with (root / 'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        scores = {side: read(root / side / 'source-scores.json') for side in GPUS}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Missing independent Practical attribution scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root / 'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passing = {side:{name: s['small'][name]['meets_source_threshold'] for name in GRAFTS} for side, s in scores.items()}
    atomic(root / 'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0, small_passes=passing))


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
