"""Retrain the native dual-stage priors using clean IQ and frozen waveform teachers."""

import argparse
import os
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, tensor, write
from experiments.pamf_lora_main import dura_real_gain_source_dual_stage_run as previous
from experiments.pamf_lora_main.dura_real_gain_observation_increment import Observation, ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_source_dual_stage import SourceDualStage
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage import balanced_schedule
from experiments.pamf_lora_main.dura_real_gain_waveform_trajectory import normalized_error, waveform_trajectory_loss
from experiments.pamf_lora_main.publish import release, release_commit
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-r17-waveform-trajectory-s2026122681-r02'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_waveform_trajectory_run'
WISIG_R17 = '20261020-phase1-restoration-unrolled-selfsup-s2026092701-m2-r17'
core, swap, joint, coverage = previous.core, previous.swap, previous.joint, previous.coverage
RX = dict(lora='b210_2', wisig='14-7')
COUNTS = dict(lora=800, wisig=1200)
SEEDS = dict(lora=2026122681, wisig=2026122689)
VIEWS = dict(lora=('clean', 'practical_low_urban'), wisig=previous.VIEWS['wisig'])
WISIG_HISTORY = (*previous.WISIG_HISTORY, previous)
EXCLUSIONS = dict(lora=[], wisig=[entry.RUN for entry in WISIG_HISTORY])
ARMS = (*previous.ARMS[:-1], 'recognizer_guided', 'increment_parent')
STEPS, LR, BATCH = previous.STEPS, previous.LR, previous.BATCH


def panel(rt, dataset):
    rng = np.random.default_rng(SEEDS[dataset])
    runs = Path(rt['project']) / 'runs'
    fixed = dict(run_id=RUN, dataset=dataset, receiver=RX[dataset], count=COUNTS[dataset],
                 seed=SEEDS[dataset], status='FIXED_BEFORE_PREDICTION', historic_exposure=True,
                 excluded_panels=EXCLUSIONS[dataset])
    if dataset == 'lora':
        return dict(fixed, blind_order_indices=rng.choice(2000, COUNTS[dataset], replace=False).tolist())

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    used = []
    for entry in WISIG_HISTORY:
        old, _ = entry.frozen(runs / entry.RUN / dataset, dataset)
        rows = old['reference_indices']
        if ids[rows].tolist() != old['physical_ids']:
            raise ValueError('Earlier WiSig target packet order differs')
        used.extend(rows)
    available = np.setdiff1d(receiver_indices(ids, swap.WISIG_RX_INDEX), used)
    if len(available) != 14400:
        raise ValueError('Expected the complement of eight preceding WiSig screens')
    rows = rng.choice(available, COUNTS[dataset], replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(),
                receiver_index=swap.WISIG_RX_INDEX)


def fit_identity(dataset):
    return dict(core.fit_identity(dataset), run_id=RUN, seed=previous.SEEDS[dataset], steps=STEPS,
                evaluation_seed=SEEDS[dataset], source_prior_initialization='fresh_both_stages',
                waveform_teacher=core.RUN if dataset == 'lora' else WISIG_R17,
                new_fit_recognizer_weights_reads=0, new_fit_recognizer_outputs_reads=0)


def load_guide(rt, dataset, native_parent, device):
    if dataset == 'lora':
        def guide(raw, observation, action):
            first, final, _ = native_parent.refine(observation, action)
            return first, final
        return guide

    from experiments.pamf_r17_fidelity.runtime import validate_teacher_root
    from experiments.pamf_unrolled_restore.runtime import load_checkpoint

    parent = Path(rt['project']) / 'runs' / WISIG_R17
    validate_teacher_root(parent)
    model, proof = load_checkpoint(parent / 'unroll_unshared/native_map_prior/final.pt', device)
    if (proof['candidate'], proof['epoch'], proof['updates']) != ('unroll_unshared', 20, 4940):
        raise ValueError('Expected the original source-qualified waveform R17')
    model.eval().requires_grad_(False)

    def guide(raw, observation, action):
        stages, *_ = model.stage_outputs(pair(raw))
        return tuple(complex_iq(stage) for stage in stages[-2:])

    return guide


def move_observation(observation, device):
    return Observation(*(value.to(device) for value in observation))


@torch.no_grad()
def prepare(model, guide, views, dataset, device):
    storage = views[0].device
    observations, distilled = [], []
    for index, view in enumerate(views):
        for block in view.split(core.CACHE_BATCH[dataset]):
            raw = block.to(device)
            context, action = model.observe(raw)
            observations.append(move_observation(context, storage))
            if index < 2:
                distilled.append(torch.stack(guide(raw, context, action)).to(storage))
    return (Observation(*(torch.cat(fields) for fields in zip(*observations, strict=True))),
            torch.cat(distilled, dim=1))


def real_source_smoke(model, guide, left, right, clean, dataset, device):
    wave = torch.cat((left, right, clean)).to(device)
    context, action = model.observe(wave)
    with torch.no_grad():
        endpoints = torch.stack(guide(wave, context, action))
    if endpoints.shape != (2, *wave.shape) or endpoints.dtype != wave.dtype or not bool(endpoints.isfinite().all()):
        raise ValueError('Expected two finite waveform teacher stages on the real legal source')
    first, final, anchor = model.refine(context, action)
    for restored in (*core.restore(model, wave, dataset, readout=True), first, final):
        torch.testing.assert_close(restored, anchor, atol=3e-6, rtol=0)
    stages = torch.stack((first, final)).unflatten(1, (3, len(clean)))
    loss = waveform_trajectory_loss(stages, endpoints.unflatten(1, (3, len(clean))), clean.to(device),
                                    anchor.unflatten(0, (3, len(clean))))
    biases = [prior.temporal.out.bias for prior in model.priors]
    for grad in torch.autograd.grad(loss, biases):
        if not bool(grad.isfinite().all() & (grad.abs().sum() > 0.)):
            raise ValueError('Each new waveform prior must receive a finite real-source gradient')
    print('WAVEFORM_TRAJECTORY_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)


def fit(rt, root, model, guide, allowed):
    dataset, device = rt['dataset'], swap.budget.BASE.DEVICE
    storage = 'cpu' if dataset == 'lora' else device
    rng = np.random.default_rng(previous.SEEDS[dataset])
    views, unused_logits, training, reserve = core.previous.source_pairs(
        rt, dataset, allowed, None, storage, rng, per_group=coverage.PER_SESSION[dataset], reserve=previous.RESERVE)
    if unused_logits is not None:
        raise ValueError('Waveform training must not consume frozen recognizer outputs')
    real_source_smoke(model, guide, *(view[:2] for view in views), dataset, device)
    started = monotonic()
    torch.cuda.reset_peak_memory_stats()
    contexts, distilled = prepare(model, guide, views, dataset, device)
    batch = BATCH[dataset]
    offsets = len(views[0]) * torch.arange(3, device=storage)[:, None]
    groups, size = training.shape
    schedule = tensor(training.reshape(-1)[balanced_schedule(groups, size, STEPS, batch, rng)], storage)
    torch.cuda.synchronize()
    cache_seconds = monotonic() - started
    started = monotonic()
    params = list(model.priors.parameters())
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.01)
    for step, indices in enumerate(schedule, start=1):
        rows = offsets + indices
        context = move_observation(contexts.take(rows.flatten()), device)
        targets = distilled[:, rows[:2].flatten()].to(device).unflatten(1, (2, batch))
        first, final, anchor = core.refine_cached(model, context)
        stages = torch.stack((first, final)).unflatten(1, (3, batch))
        loss = waveform_trajectory_loss(stages, targets, views[2][indices].to(device), anchor.unflatten(0, (3, batch)))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 80 == 0:
            print('WAVEFORM_TRAJECTORY_FIT', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    seconds, peak = monotonic() - started, torch.cuda.max_memory_allocated()
    with (root / 'priors.pt').open('xb') as stream:
        torch.save(model.priors.state_dict(), stream)
    print('WAVEFORM_TRAJECTORY_WEIGHTS_SAVED', dataset, STEPS, flush=True)

    held = tensor(reserve, storage)
    before, after = [], []
    with torch.no_grad():
        for indices in held.split(core.CACHE_BATCH[dataset]):
            context = move_observation(contexts.take((offsets + indices).flatten()), device)
            _, restored, anchor = core.refine_cached(model, context)
            clean = views[2][indices].to(device)
            power = clean.abs().square().mean(-1).clamp_min(1e-7)
            before.append(normalized_error(anchor.unflatten(0, (3, len(indices))), clean, power))
            after.append(normalized_error(restored.unflatten(0, (3, len(indices))), clean, power))
    write(root / 'fit.json', dict(fit_identity(dataset), status='FIT_FROZEN', selection='fixed final source step',
          source_anchor=model.anchor_type, training_rows=int(training.size), source_holdout_rows=len(held),
          fit_pair_cache_seconds=cache_seconds, train_seconds=seconds, peak_cuda_allocated_bytes=peak,
          source_holdout_nmse_before=torch.cat(before, dim=1).mean(1).tolist(),
          source_holdout_nmse_after=torch.cat(after, dim=1).mean(1).tolist(),
          source_holdout_views=['left', 'right', 'clean'], waveform_teacher_forward_packets=2 * len(views[0]) + 6,
          parameters=sum(p.numel() for p in model.parameters()), trainable_parameters=sum(p.numel() for p in params)))


def target_batches(rt, fixed, batch):
    if fixed['dataset'] == 'wisig':
        return previous.target_batches(rt, fixed, batch)
    return swap.target_batches(rt, fixed, batch)


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected one registered physical GPU')
    numerical_policy()
    torch.manual_seed(previous.SEEDS[dataset])
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    project = Path(rt['project'])
    original, source, allowed, inherited, _ = swap.budget.BASE.bind_source(rt, teacher_factory=lambda *_: None)
    proof, state = swap.budget.formal.fit_state(rt)
    device = swap.budget.BASE.DEVICE
    short = TrustedStageRecovery(inherited, proof['source_anchor']).to(device).eval()
    short.load_state_dict(state, strict=True)
    short.requires_grad_(False)
    parent = ObservationIncrement(short).to(device).eval().requires_grad_(False)
    parent.priors.load_state_dict(joint.retention.load_parent(rt, dataset), strict=True)
    torch.manual_seed(previous.SEEDS[dataset])
    model = SourceDualStage(short).to(device).eval()
    del state, inherited
    guide = load_guide(rt, dataset, parent, device)
    fit(rt, root, model, guide, allowed)
    del guide

    archived = project / 'runs' / previous.RUN / dataset
    fit_receipt = read(archived / 'fit.json')
    if any(fit_receipt.get(k) != v for k, v in dict(previous.fit_identity(dataset), status='FIT_FROZEN').items()):
        raise ValueError('Expected the archived recognizer-guided matched architecture comparator')
    supervised = SourceDualStage(short).to(device).eval().requires_grad_(False)
    supervised.priors.load_state_dict(torch.load(archived / 'priors.pt', map_location=device, weights_only=True), strict=True)
    reader = original.joint.source_teacher(rt, dataset)

    def readouts(restorer, context, action):
        return (*previous.comparison(restorer, context, action), supervised.refine(context, action)[1])

    core.predict(rt, root, model, original, source, reader, allowed, panel_builder=panel, counts=COUNTS,
                 arm_names=ARMS, reference=parent, target_loader=target_batches, arm_readouts=readouts, views=VIEWS)


def frozen(root, dataset):
    return core.frozen(root, dataset, run_id=RUN, counts=COUNTS, arm_names=ARMS, seeds=SEEDS,
                       fit_contract=fit_identity, excluded_panels=EXCLUSIONS, receivers=RX, views=VIEWS)


def summarize(dataset, predictions, labels, *, receiver, seed):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import finish, paired

    result = finish(dataset, predictions, labels, receiver=receiver, seed=seed)
    result.update(run_id=RUN, views=list(VIEWS[dataset]), accuracy_percent={}, paired_by_view={}, tx_accuracy={})
    candidate = predictions['candidate']
    for arm, decisions in predictions.items():
        result['accuracy_percent'][arm] = {view: float(100 * (value == labels).mean()) for view, value in decisions.items()}
    for view in VIEWS[dataset]:
        result['paired_by_view'][view] = {name: paired(candidate[view], values[view], labels, seed)
                                         for name, values in predictions.items() if name != 'candidate'}
        hit = {name: values[view] == labels for name, values in predictions.items()}
        result['tx_accuracy'][view] = {str(tx): dict(count=int((labels == tx).sum()),
            correct={name: int((rows & (labels == tx)).sum()) for name, rows in hit.items()}) for tx in np.unique(labels)}
    return result


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scoring and a new output are required')
    side = args.dataset
    fixed, arms = frozen(args.screen, side)
    frozen(args.other_screen, 'wisig' if side == 'lora' else 'lora')
    candidate = arms.pop('candidate')
    if side == 'lora':
        result = scoring.score_lora(args, fixed, candidate, additional=arms, summarize=summarize, views=VIEWS[side])
    else:
        result = scoring.score_wisig(args, fixed, candidate, additional=arms, summarize=summarize,
                                     verify_receiver=True, views=VIEWS[side])
    write(args.output, result)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    dependencies = [releases / (core.RUN + '-release'), runs / REFERENCE, target, runs / WISIG_R17,
                    releases / (swap.budget.BASE.FORMAL_PARENT + '-release')]
    dependencies.extend(runs / entry.RUN / 'wisig' for entry in WISIG_HISTORY)
    for side in swap.DATASETS:
        dependencies.extend((runs / core.RUN / side, runs / swap.budget.short.RUNS[side],
                             runs / swap.budget.BASE.PARENT / side, runs / swap.budget.BASE.CACHE / side,
                             runs / coverage.RUNS[side], runs / previous.RUN / side))
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(args.repo), run_root=str(runs / RUN),
              release_root=str(releases / (RUN + '-release')), native_target_root=str(target),
              external_releases=list(map(str, dependencies)))
    release(args.repo, args.output, rt, args.ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    w = sub.add_parser('worker')
    w.add_argument('runtime', type=Path)
    w.add_argument('dataset', choices=swap.DATASETS)
    w.add_argument('gpu', type=int, choices=swap.budget.GPU_PRIORITY)
    launch = sub.add_parser('publish')
    for key in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--' + key, type=Path, required=True)
    audit = sub.add_parser('score')
    audit.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for key in ('screen', 'other-screen', 'output', 'project', 'dataset-root', 'control-root', 'historical-root'):
        audit.add_argument('--' + key, type=Path, required=key in ('screen', 'other-screen', 'output'))
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
    elif args.action == 'score':
        score(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong waveform-trajectory runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
