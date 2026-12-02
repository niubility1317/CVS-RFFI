"""Read fixed recovery stages on two previously registered worst-receiver panels."""

import argparse
import importlib
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_terminal_blend_run as preceding
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.publish import release, release_commit
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


LORA_RUN = '20261202-phase1-unified-r17-stage-readout-s2026122411-r01'
RUN = '20261202-phase1-unified-r17-stage-readout-s2026122411-r02'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_stage_readout'
swap = preceding.swap
NATIVE_ARMS = ('local_gain', 'r02', 'r07_only', 'r17_stage1', 'r17_stage2', 'candidate')
DURA_ARMS = ('dura_coarse', 'dura_action_only', 'dura_stage1', 'dura_replay')
ARMS = dict(lora=NATIVE_ARMS, wisig=(*NATIVE_ARMS, *DURA_ARMS))
DURA_RELEASE = 'pamf_stage2_inference_20261021_r01'
DURA_RUN = '20261021-phase1-restoration-R65-four-route-s2026092701-m4-r69'


def dura_control(project):
    # The source R17 bootstrap also imports the canonical package. Give the
    # fixed DURA control its own module name so its relative imports stay locked.
    archive = project / 'releases' / DURA_RELEASE / 'experiments' / 'pamf_stage2_inference'
    package = '_registered_dura_v1_control'
    spec = spec_from_file_location(package, archive / '__init__.py', submodule_search_locations=[str(archive)])
    if spec is None or spec.loader is None:
        raise ValueError('Expected the fixed archived DURA package')
    module = module_from_spec(spec)
    sys.modules[package] = module
    spec.loader.exec_module(module)
    engine, runtime, program = (importlib.import_module(f'{package}.{name}') for name in ('engine', 'runtime', 'program'))
    model, payload = runtime.load_model(SimpleNamespace(parent_run=project / 'runs' / DURA_RUN), swap.budget.BASE.DEVICE)
    if payload.get('data_contract') != 'original7/63/30':
        raise ValueError('Expected the original DURA source contract for standalone evaluation')
    return engine.InferenceEngine(model, reader=None, reuse=True, graph=True, native=False), program


def observation_stats(observed, coarse, action, variance):
    power = observed.abs().square().mean(-1).clamp_min(1e-12)
    return torch.stack((variance / power,
                        (action(coarse) - observed).abs().square().mean(-1) / power,
                        action.image.abs().square().mean(-1) / action.main.abs().square().mean(-1).clamp_min(1e-12)),
                       dim=1)


def likelihood_only(observed, coarse, action, variance):
    return weighted_map(action, observed, coarse, variance, steps=2, initial=coarse)


def native_stages(model, raw):
    restored, info = model.recover(raw, readout=True)
    local = restored[1]
    first, second, final = info.signals
    coarse = info.coarse * info.scale
    solved = likelihood_only(info.observed, info.coarse, info.action, info.variance) * info.scale
    waves = dict(zip(NATIVE_ARMS, (local, coarse, solved, first, second, final), strict=True))
    stats = observation_stats(info.observed, info.coarse, info.action, info.variance)
    return waves, stats


def dura_stages(engine, program, raw):
    received = pair(raw)
    model = engine.pipeline.model
    stage1 = []

    def record(_, inputs):
        stage1.append(complex_iq(inputs[0][:, 4:6]))

    with model.prior[1].register_forward_pre_hook(record):
        result, variance, action, base, valid = program.outputs(model, received, reuse=True)
    if len(stage1) != 1 or not bool(valid):
        raise ValueError('Expected the complete fixed DURA two-stage replay')
    coarse = complex_iq(base)
    solved = likelihood_only(raw, coarse, action, variance[:, 0])
    waves = dict(zip(DURA_ARMS, (coarse, solved, stage1[0], complex_iq(result)), strict=True))
    return waves, observation_stats(raw, coarse, action, variance[:, 0])


def decisions(waves, raw, teacher, dataset):
    if any(v.shape != raw.shape or v.dtype != raw.dtype or not bool(v.isfinite().all()) for v in waves.values()):
        raise ValueError('Each diagnostic readout must return finite full native IQ')
    values = {}
    for name, value in waves.items():
        logits = teacher(value)
        if logits.shape != (len(raw), swap.CLASSES[dataset]) or not bool(logits.isfinite().all()):
            raise ValueError('Invalid original default-head logits')
        values[name] = np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy()
    return values


@torch.no_grad()
def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('The GPU binding differs from the registered worker')
    numerical_policy()
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    original, source, allowed, inherited, teacher = swap.budget.BASE.bind_source(rt)
    proof, state = swap.budget.formal.fit_state(rt)
    model = TrustedStageRecovery(inherited, proof['source_anchor']).to(swap.budget.BASE.DEVICE).eval()
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    del state

    dura, program = dura_control(Path(rt['project'])) if dataset == 'wisig' else (None, None)

    def classify(batch):
        raw = original.joint.as_complex(np.array(batch, copy=True))
        waves, native = native_stages(model, raw)
        stats = {'native': native}
        if dura is not None:
            stages, physical = dura_stages(dura, program, raw)
            waves.update(stages)
            stats['dura'] = physical
        if tuple(waves) != ARMS[dataset] or any(not bool(x.isfinite().all()) for x in stats.values()):
            raise ValueError('The registered stages and observation scalars must be complete and finite')
        values = decisions(waves, raw, teacher, dataset)
        return values, {name: np.from_dlpack(x.cpu()).copy() for name, x in stats.items()}

    source_sample = original.joint.source_io.packet_arrays(source, allowed[:2], dataset)
    raw = original.joint.as_complex(np.array(source_sample, copy=True))
    original_output = preceding.restore(model, raw, dataset)
    torch.testing.assert_close(native_stages(model, raw)[0]['candidate'], original_output, atol=0, rtol=0)
    if dura is not None:
        official, = dura(pair(raw))
        torch.testing.assert_close(dura_stages(dura, program, raw)[0]['dura_replay'], complex_iq(official),
                                   atol=2e-5, rtol=2e-5)
        sampled = classify(np.concatenate([source_sample] * 64))[0]
        actual = classify(source_sample)[0]
        if any(not np.array_equal(sampled[name], np.tile(actual[name], 64)) for name in ARMS[dataset]):
            raise ValueError('Evaluation readouts must preserve WiSig source decisions at B128')
        batch = 128
    else:
        batch = swap.budget.formal.source_smoke(lambda values: classify(values)[0]['candidate'], source_sample, dataset)
    print('STAGE_READOUT_REAL_SOURCE_SMOKE_PASS', dataset, batch, flush=True)

    previous = Path(rt['project']) / 'runs' / preceding.RUN / dataset
    fixed, _ = preceding.frozen(previous, dataset)
    fixed = dict(fixed, run_id=RUN, inherited_panel=preceding.RUN)
    write(root / 'panel.json', fixed)
    output, physical_stats, times = {}, {}, {}
    for view, batches in preceding.target_batches(rt, fixed, batch):
        start = monotonic()
        stages = {arm: [] for arm in ARMS[dataset]}
        observed = {'native': [], **({'dura': []} if dura is not None else {})}
        for raw in batches:
            vectors, stats = classify(raw)
            for arm, prediction in vectors.items():
                stages[arm].append(prediction)
            for name, values in stats.items():
                observed[name].append(values)
        output.update({f'{view}__{name}': np.concatenate(values) for name, values in stages.items()})
        physical_stats.update({f'{view}__{name}': np.concatenate(values) for name, values in observed.items()})
        times[view] = monotonic() - start
        print('STAGE_READOUT_VIEW', dataset, view, len(output[f'{view}__candidate']), flush=True)
    validate(output, dataset)
    with (root / 'predictions.npz').open('xb') as stream:
        np.savez_compressed(stream, **output)
    with (root / 'observation-stats.npz').open('xb') as stream:
        np.savez_compressed(stream, **physical_stats)
    write(root / 'screen-frozen.json', dict(run_id=RUN, dataset=dataset, count=fixed['count'],
          views=list(preceding.VIEWS[dataset]), arms=list(ARMS[dataset]), status='PREDICTIONS_FROZEN',
          target_truth_read=False, target_fitting=False, stage_replay_seconds=times, batch=batch,
          stats_order=['variance_to_signal_power', 'coarse_forward_residual_to_signal_power', 'image_to_main_power']))


def validate(output, dataset):
    classes, count = swap.CLASSES[dataset], swap.COUNTS[dataset]
    if set(output) != {f'{v}__{arm}' for v in preceding.VIEWS[dataset] for arm in ARMS[dataset]}:
        raise ValueError('Every preregistered stage must close before truth')
    if any(v.shape != (count,) or v.dtype != np.int16 or ((v < 0) | (v >= classes)).any() for v in output.values()):
        raise ValueError('Invalid complete-stage decision vector')


def frozen(root, dataset):
    fixed, mark = read(root / 'panel.json'), read(root / 'screen-frozen.json')
    identity = dict(run_id=LORA_RUN if dataset == 'lora' else RUN, dataset=dataset, count=swap.COUNTS[dataset])
    if any(fixed.get(k) != v or mark.get(k) != v for k, v in identity.items()):
        raise ValueError('Expected the registered stage screen identity')
    expected = dict(status='PREDICTIONS_FROZEN', target_truth_read=False, target_fitting=False,
                    views=list(preceding.VIEWS[dataset]), arms=list(ARMS[dataset]))
    if any(mark.get(k) != v for k, v in expected.items()):
        raise ValueError('The diagnostic prediction matrix is incomplete')
    if (fixed.get('status'), fixed.get('receiver'), fixed.get('seed'), fixed.get('inherited_panel')) != (
            'FIXED_BEFORE_PREDICTION', preceding.RX[dataset], preceding.SEEDS[dataset], preceding.RUN):
        raise ValueError('The fixed worst-receiver panel differs')
    with np.load(root / 'predictions.npz', allow_pickle=False) as archive:
        values = dict(archive)
    validate(values, dataset)
    return fixed, {name: {v: values[f'{v}__{name}'] for v in preceding.VIEWS[dataset]} for name in ARMS[dataset]}


def carry_lora(rt, destination):
    source = Path(rt['project']) / 'runs' / LORA_RUN / 'lora'
    frozen(source, 'lora')
    for name in ('panel.json', 'screen-frozen.json', 'predictions.npz', 'observation-stats.npz'):
        with (source / name).open('rb') as src, (destination / name).open('xb') as dst:
            copyfileobj(src, dst)


def summarize(dataset, predictions, labels, *, receiver, seed):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as score

    views = preceding.VIEWS[dataset]
    strong = 'real_gain' if dataset == 'lora' else 'dura'
    replays = {'candidate': 'short_1200', **({'dura_replay': 'dura'} if dataset == 'wisig' else {})}
    transitions = [('direct', 'r02'), ('r02', 'r07_only'), ('local_gain' if dataset == 'lora' else 'r02', 'r17_stage1'),
                   ('r17_stage1', 'r17_stage2'), ('r17_stage2', 'candidate')]
    if dataset == 'wisig':
        transitions += [('direct', 'dura_coarse'), ('dura_coarse', 'dura_action_only'),
                        ('dura_coarse', 'dura_stage1'), ('dura_stage1', 'dura_replay')]
    view_results = {}
    for v in views:
        stage = {name: val[v] for name, val in predictions.items()}
        compared = {name: score.paired(pred, stage[strong], labels, seed) for name, pred in stage.items() if name != strong}
        class_results = {}
        for tx in np.unique(labels):
            rows = labels == tx
            class_results[str(tx)] = dict(count=int(rows.sum()), correct={k: int((value[rows] == labels[rows]).sum())
                                                                       for k, value in stage.items()})
        view_results[v] = dict(correct={k: int((value == labels).sum()) for k, value in stage.items()},
                               accuracy_percent={k: 100. * float((value == labels).mean()) for k, value in stage.items()},
                               vs_strong=compared, strong=strong, by_label=class_results,
                               replay_differences={name: int((stage[name] != stage[other]).sum()) for name, other in replays.items()},
                               transitions={f'{a}__{b}': score.paired(stage[b], stage[a], labels, seed) for a, b in transitions})
    return dict(run_id=RUN, status='TARGET_SCREEN_SCORED', dataset=dataset, receiver=receiver, count=len(labels), truth_last=True,
                formal_acceptance_complete=False, diagnostic_only=True, promote=False, historic_exposure=True, views=view_results)


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scorer

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scoring with an unused output required')
    dataset = args.dataset
    fixed, stages = frozen(args.screen, dataset)
    frozen(args.other_screen, 'wisig' if dataset == 'lora' else 'lora')
    panel, previous = preceding.frozen(args.previous, dataset)
    if dict(panel, run_id=LORA_RUN if dataset == 'lora' else RUN, inherited_panel=preceding.RUN) != fixed:
        raise ValueError('The repeated physical packet order differs')
    stages['terminal_blend'] = previous
    stages['short_1200'] = swap.archived(args.short, dataset, fixed, swap.budget.short.RUNS[dataset],
                                        views=preceding.VIEWS[dataset])
    candidate = stages.pop('candidate')
    methods = ('native', 'dura') if dataset == 'wisig' else ('native',)
    with np.load(args.screen / 'observation-stats.npz', allow_pickle=False) as data:
        if set(data.files) != {f'{v}__{m}' for v in preceding.VIEWS[dataset] for m in methods}:
            raise ValueError('Expected the registered observation statistic rows')
        stats = {name: data[name] for name in data.files}
    if any(a.shape != (fixed['count'], 3) or not np.isfinite(a).all() for a in stats.values()):
        raise ValueError('Invalid observation statistic rows')
    if dataset == 'lora':
        result = scorer.score_lora(args, fixed, candidate, additional=stages, summarize=summarize)
    else:
        result = scorer.score_wisig(args, fixed, candidate, additional=stages, summarize=summarize, verify_receiver=True,
                                    views=preceding.VIEWS[dataset])
    result['observation_stats'] = {name: np.quantile(a, [.1, .5, .9], axis=0).tolist() for name, a in stats.items()}
    write(args.output, result)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    dependencies = [runs / preceding.RUN, runs / LORA_RUN / 'lora', runs / REFERENCE, runs / DURA_RUN, releases / DURA_RELEASE, target,
                    releases / (swap.budget.BASE.FORMAL_PARENT + '-release')]
    for dataset in swap.DATASETS:
        dependencies.extend((runs / swap.budget.short.RUNS[dataset], runs / swap.budget.BASE.PARENT / dataset,
                             runs / swap.budget.BASE.CACHE / dataset))
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(args.repo), run_root=str(runs / RUN),
              release_root=str(releases / (RUN + '-release')), native_target_root=str(target),
              external_releases=list(map(str, dependencies)))
    release(args.repo, args.output, rt, args.ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    work = sub.add_parser('worker')
    work.add_argument('runtime', type=Path)
    work.add_argument('dataset', choices=swap.DATASETS)
    work.add_argument('gpu', type=int, choices=swap.budget.GPU_PRIORITY)
    upload = sub.add_parser('publish')
    for key in ('repo', 'output', 'context', 'ssh-config'):
        upload.add_argument('--' + key, type=Path, required=True)
    audit = sub.add_parser('score')
    audit.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for key in ('screen','other-screen','short','previous','output','project','dataset-root','control-root','historical-root'):
        audit.add_argument('--'+key, type=Path, required=key in ('screen', 'other-screen', 'short', 'previous', 'output'))
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
    elif args.action == 'score':
        score(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong stage readout runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, lora_readback=carry_lora)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
