"""Replay the frozen time-frequency head with selected edit components muted."""

import argparse
import os
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_frozen_time_frequency_run as prior
from experiments.pamf_lora_main.dura_real_gain_frozen_time_frequency import FrozenTimeFrequencyIncrement
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-spectral-components-s2026122591-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_spectral_components_run'
swap, core = prior.swap, prior.core
EDITS = {
    'candidate': (),
    'no_angle': (1,),
    'no_quadrature': (3,),
    'no_angle_or_quadrature': (1, 3),
    'no_adjoint_edit': (2, 3),
    'polar_only': (2, 3, 4, 5),
}
ARMS = ('increment_parent', *EDITS)


def panel_from(fixed):
    return dict(fixed, run_id=RUN, panel_origin=prior.RUN)


def require_replay(arms, archived):
    for arm in ('candidate', 'increment_parent'):
        if any(not np.array_equal(predictions, archived[arm][view]) for view, predictions in arms[arm].items()):
            raise ValueError(f'Replayed {arm} decisions differ from the exact archived physical rows')


@torch.no_grad()
def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the registered physical CUDA device')
    numerical_policy()
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    archive = Path(rt['project']) / 'runs' / prior.RUN / dataset
    fixed, archived = prior.frozen(archive, dataset)
    original, source, allowed, inherited, teacher = swap.budget.BASE.bind_source(rt)
    proof, weights = swap.budget.formal.fit_state(rt)
    device = swap.budget.BASE.DEVICE
    short = TrustedStageRecovery(inherited, proof['source_anchor']).to(device).eval()
    short.load_state_dict(weights, strict=True)
    model = FrozenTimeFrequencyIncrement(short).to(device).eval().requires_grad_(False)
    del weights, short, inherited
    for module, name in ((model.priors, 'priors.pt'), (model.spectral, 'spectral.pt')):
        module.load_state_dict(torch.load(archive / name, map_location=device, weights_only=True), strict=True)

    def wave_from(raw):
        return original.joint.as_complex(np.array(raw, copy=True))

    def classify(wave, restored):
        if restored.shape != wave.shape or restored.dtype != wave.dtype:
            raise ValueError('Every readout must retain the native IQ contract')
        logits = teacher(restored)
        if logits.shape != (len(wave), swap.CLASSES[dataset]) or not bool(
                restored.isfinite().all() & logits.isfinite().all()):
            raise ValueError('Restored IQ and default-head decisions must be finite')
        return np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy()

    def predict(raw):
        wave = wave_from(raw)
        desc = model.describe(*model.observe(wave))
        fields = model.spectral_fields(desc)
        yield 'increment_parent', classify(wave, desc.parent)
        for arm, mask in EDITS.items():
            yield arm, classify(wave, model.apply_spectral_edit(desc, fields, mask))

    sample = original.joint.source_io.packet_arrays(source, allowed[:2], dataset)
    wave = wave_from(sample)
    desc = model.describe(*model.observe(wave))
    fields = model.spectral_fields(desc)
    torch.testing.assert_close(model.apply_spectral_edit(desc, fields, tuple(range(6))), desc.parent, atol=0., rtol=0.)
    torch.testing.assert_close(model.apply_spectral_edit(desc, fields), core.restore(model, wave, dataset), atol=0., rtol=0.)
    if tuple(name for name, _ in predict(sample)) != ARMS:
        raise ValueError('Missing a native source smoke readout')
    batch = read(archive / 'source-b1.json')['batch']
    print('SPECTRAL_COMPONENTS_REAL_SOURCE_SMOKE_PASS', dataset, batch, flush=True)
    write(root / 'panel.json', panel_from(fixed))

    output = {}
    for view, batches in core.previous.target_batches(rt, fixed, batch):
        decisions = {arm: [] for arm in ARMS}
        for raw in batches:
            for arm, decision in predict(raw):
                decisions[arm].append(decision)
        output.update({f'{view}__{arm}': np.concatenate(values) for arm, values in decisions.items()})
        print('SPECTRAL_COMPONENTS_VIEW', dataset, view, fixed['count'], flush=True)
    core.validate(output, dataset, counts=prior.COUNTS, arm_names=ARMS)
    arms = unpack(output, dataset)
    require_replay(arms, archived)
    with (root / 'predictions.npz').open('xb') as stream:
        np.savez_compressed(stream, **output)
    write(root / 'screen-frozen.json', marker(dataset))


def unpack(output, dataset):
    return {arm: {v: output[f'{v}__{arm}'] for v in prior.VIEWS[dataset]} for arm in ARMS}


def marker(dataset):
    return dict(run_id=RUN, dataset=dataset, count=prior.COUNTS[dataset], arms=list(ARMS),
                views=list(prior.VIEWS[dataset]), status='PREDICTIONS_FROZEN', target_truth_read=False,
                target_fitting=False, checkpoint_origin=prior.RUN, exact_archived_decisions=True)


def frozen(root, dataset):
    fixed = read(root / 'panel.json')
    if read(root / 'screen-frozen.json') != marker(dataset) or any(fixed.get(k) != v for k, v in dict(
            run_id=RUN, panel_origin=prior.RUN, dataset=dataset, receiver=prior.RX[dataset],
            status='FIXED_BEFORE_PREDICTION', count=prior.COUNTS[dataset], seed=prior.SEEDS[dataset]).items()):
        raise ValueError('Expected all fixed readouts on the registered historical panel')
    with np.load(root / 'predictions.npz', allow_pickle=False) as archive:
        output = {key: archive[key] for key in archive.files}
    core.validate(output, dataset, counts=prior.COUNTS, arm_names=ARMS)
    return fixed, unpack(output, dataset)


def summarize(dataset, predictions, labels, *, receiver, seed):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import paired

    strong = 'real_gain' if dataset == 'lora' else 'dura'
    result = {}
    for view in prior.VIEWS[dataset]:
        pred = {arm: values[view] for arm, values in predictions.items()}
        hit = {arm: value == labels for arm, value in pred.items()}
        controls = ('candidate', 'increment_parent', 'direct', 'dura', 'real_gain')
        comparisons = {arm: {base: paired(pred[arm], pred[base], labels, seed)
                             for base in controls if base != arm} for arm in EDITS}
        cells = ('candidate', 'no_angle', 'no_quadrature', 'no_angle_or_quadrature')
        full, no_a, no_q, neither = (hit[arm].astype(np.int8) for arm in cells)
        factorial = full - no_a - no_q + neither
        rng = np.random.default_rng(seed + 8)
        draws = rng.integers(0, len(labels), size=(2000, len(labels)))
        union = np.logical_or.reduce([hit[arm] for arm in ARMS])
        result[view] = dict(correct={arm: int(rows.sum()) for arm, rows in hit.items()},
                            paired=comparisons, angle_quadrature_interaction=int(factorial.sum()),
                            interaction_ci95_pp=(100*np.quantile(factorial[draws].mean(1), (.025, .975))).tolist(),
                            union_correct=int(union.sum()), jointly_missed_strong_correct=int((~union & hit[strong]).sum()),
                            by_tx={str(tx): dict(count=int((labels == tx).sum()),
                                                correct={arm: int((rows & (labels == tx)).sum())
                                                         for arm, rows in hit.items()}) for tx in np.unique(labels)})
    return dict(run_id=RUN, status='TARGET_SCREEN_SCORED', dataset=dataset, receiver=receiver,
                count=len(labels), truth_last=True, promote=False, diagnostic_only=True, historic_exposure=True,
                views=result)


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scoring must use an unused destination')
    side = args.dataset
    other = 'wisig' if side == 'lora' else 'lora'
    fixed, arms = frozen(args.screen, side)
    frozen(args.other_screen, other)
    archived_panel, archived = prior.frozen(args.reference, side)
    if fixed != panel_from(archived_panel):
        raise ValueError('Ablations must be scored on the exact prior physical rows')
    require_replay(arms, archived)
    candidate = arms.pop('candidate')
    if side == 'lora':
        result = scoring.score_lora(args, fixed, candidate, additional=arms, summarize=summarize)
    else:
        result = scoring.score_wisig(args, fixed, candidate, additional=arms, summarize=summarize,
                                     verify_receiver=True, views=prior.VIEWS[side])
    write(args.output, result)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage_run import RUNS as cache

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    dependencies = [runs / prior.RUN, runs / REFERENCE, target, releases / (swap.budget.BASE.FORMAL_PARENT + '-release')]
    for side in swap.DATASETS:
        dependencies.extend((runs / swap.budget.short.RUNS[side], runs / swap.budget.BASE.PARENT / side,
                             runs / swap.budget.BASE.CACHE / side, runs / cache[side]))
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(args.repo), run_root=str(runs / RUN),
              release_root=str(releases / (RUN + '-release')), native_target_root=str(target),
              external_releases=list(map(str, dependencies)))
    release(args.repo, args.output, rt, args.ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    job = sub.add_parser('worker')
    job.add_argument('runtime', type=Path)
    job.add_argument('dataset', choices=swap.DATASETS)
    job.add_argument('gpu', type=int, choices=swap.budget.GPU_PRIORITY)
    launch = sub.add_parser('publish')
    for key in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--' + key, type=Path, required=True)
    audit = sub.add_parser('score')
    audit.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for key in ('screen', 'other-screen', 'reference', 'output', 'project', 'dataset-root', 'control-root', 'historical-root'):
        audit.add_argument('--' + key, type=Path, required=key in ('screen', 'other-screen', 'reference', 'output'))
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
    elif args.action == 'score':
        score(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong spectral ablation runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
