"""Fit a shared real-gain prior for an additional DURA solve on unlocked test rows."""

import argparse
import os
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, tensor, write
from experiments.pamf_lora_main import dura_real_gain_frozen_time_frequency_run as spectral
from experiments.pamf_lora_main.dura_real_gain_continuation import ContinuationContext, ContinuationIncrement
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage import balanced_schedule
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-cg-continuation-s2026122621-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_continuation_run'
core, swap, joint = spectral.core, spectral.swap, spectral.joint
RX = dict(lora='rtl_4', wisig=spectral.RX['wisig'])
COUNTS = dict(lora=800, wisig=1200)
SEEDS = dict(lora=2026122621, wisig=2026122629)
VIEWS = dict(lora=('clean', 'practical_low_urban', 'practical_mid_urban'), wisig=spectral.VIEWS['wisig'])
WISIG_HISTORY = (swap, joint.retention.terminal, core, joint.retention, joint, spectral)
EXCLUSIONS = dict(lora=[joint.PRIORITY_RX], wisig=[module.RUN for module in WISIG_HISTORY])
ARMS = ('increment_parent', 'candidate', 'coarse_start', 'without_prior_projection', 'observation_anchor')
STEPS, PER_GROUP, HOLDOUT, LR = 1600, 256, 32, .0008


def panel(rt, dataset):
    rng = np.random.default_rng(SEEDS[dataset])
    runs = Path(rt['project']) / 'runs'
    record = dict(run_id=RUN, dataset=dataset, receiver=RX[dataset], count=COUNTS[dataset],
                  seed=SEEDS[dataset], status='FIXED_BEFORE_PREDICTION', historic_exposure=True,
                  excluded_panels=EXCLUSIONS[dataset])
    if dataset == 'lora':
        previous = runs / joint.PRIORITY_RX / 'lora'
        marker = read(previous / 'predictions-frozen.json')
        if (marker.get('status'), marker.get('code_commit'), marker.get('truth_read')) != (
                'PRIORITY_RX_PREDICTIONS_FROZEN', joint.PRIORITY_COMMIT, False) or RX[dataset] not in marker['members']:
            raise ValueError('Expected the earlier fixed RTL-4 physical rows')
        used = np.load(previous / RX[dataset] / 'positions.npy', allow_pickle=False)
        available = np.setdiff1d(np.arange(2000), used)
        if used.shape != (480,) or len(available) != 1520:
            raise ValueError('Expected 1,520 RTL-4 rows outside the registered earlier diagnostic')
        return dict(record, blind_order_indices=rng.choice(available, COUNTS[dataset], replace=False).tolist())

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    used = []
    for entry in WISIG_HISTORY:
        old, _ = entry.frozen(runs / entry.RUN / dataset, dataset)
        rows = old['reference_indices']
        if ids[rows].tolist() != old['physical_ids']:
            raise ValueError('Earlier WiSig physical IDs do not match the registered archive')
        used.extend(rows)
    available = np.setdiff1d(receiver_indices(ids, swap.WISIG_RX_INDEX), used)
    if len(available) != 16800:
        raise ValueError('Expected the complement of six registered WiSig diagnostics')
    rows = rng.choice(available, COUNTS[dataset], replace=False)
    return dict(record, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(),
                receiver_index=swap.WISIG_RX_INDEX)


def fit_identity(dataset):
    return dict(core.fit_identity(dataset), run_id=RUN, seed=SEEDS[dataset], steps=STEPS,
                frozen_parent=core.RUN, frozen_parent_commit=joint.retention.PARENT_COMMIT,
                continuation_from_scratch=True)


@torch.no_grad()
def cache_parent(model, views, teacher, dataset):
    states, scores = [], []
    for view in views:
        for block in view.split(core.CACHE_BATCH[dataset]):
            state = model.describe(*model.observe(block))
            states.append(state)
            scores.append(teacher(state.parent))
    return (ContinuationContext(*(torch.cat(fields) for fields in zip(*states, strict=True))),
            torch.cat(scores).unflatten(0, (len(views), len(views[0]))))


def fit(rt, root, model, teacher, allowed):
    dataset, device = rt['dataset'], swap.budget.BASE.DEVICE
    rng = np.random.default_rng(SEEDS[dataset])
    views, reference, training, held = core.previous.source_pairs(
        rt, dataset, allowed, teacher, device, rng, per_group=PER_GROUP, reserve=HOLDOUT)
    sample = views[0][:2]
    observation, action = model.observe(sample)
    initial = model.describe(observation, action)
    with torch.no_grad():
        proposal = model.proposal(initial)
        for mode in ('current', 'coarse', 'without_projection'):
            torch.testing.assert_close(model.readout(initial, action, proposal, mode=mode), initial.parent,
                                       atol=5e-7, rtol=5e-6)
        torch.testing.assert_close(core.restore(model, sample, dataset), initial.parent, atol=5e-7, rtol=5e-6)
    distortion = -(reference[:2].softmax(-1) * teacher(model.restore_cached(initial)).log_softmax(-1)).sum(-1).mean()
    gradient, = torch.autograd.grad(distortion, model.continuation[-1].bias)
    if not bool(gradient.isfinite().all() & (gradient.abs().sum() > 0)):
        raise ValueError('Real source no-query continuation gradient must be finite and nonzero')
    print('CG_CONTINUATION_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)

    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    cache, baseline = cache_parent(model, views, teacher, dataset)
    batch = core.BATCH[dataset]
    shape = len(views), batch
    offsets = len(reference) * torch.arange(shape[0], device=device)[:, None]
    groups, per = training.shape
    schedule = tensor(training.reshape(-1)[balanced_schedule(groups, per, STEPS, batch, rng)], device)
    fit_rows = tensor(training.reshape(-1), device)
    balance = reference[fit_rows].softmax(-1).mean(0).clamp_min(.01).rsqrt()
    torch.cuda.synchronize()
    cache_time = monotonic() - start
    start = monotonic()
    optim = torch.optim.AdamW(model.continuation.parameters(), lr=LR, weight_decay=.01)
    for step, positions in enumerate(schedule, start=1):
        state = cache.take((offsets + positions).flatten())
        restored = model.restore_cached(state)
        scores = teacher(restored).unflatten(0, shape)
        loss = core.training_loss(restored.unflatten(0, shape), scores, reference[positions],
                                  baseline[:, positions], views[2][positions], state.parent.unflatten(0, shape), balance)
        clean = -(reference[positions].softmax(-1) * scores[2].log_softmax(-1)).sum(-1).mean()
        loss = loss + .20 * clean
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.continuation.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        if step == 1 or step % 100 == 0:
            print('CG_CONTINUATION_FIT', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    train_time, peak = monotonic() - start, torch.cuda.max_memory_allocated()
    with (root / 'continuation.pt').open('xb') as stream:
        torch.save(model.continuation.state_dict(), stream)
    print('CG_CONTINUATION_WEIGHTS_SAVED', dataset, STEPS, flush=True)

    take = tensor(held, device)
    positions = (offsets + take).flatten()
    with torch.no_grad():
        after = torch.cat([teacher(model.restore_cached(cache.take(block)))
                           for block in positions.split(core.CACHE_BATCH[dataset])]).unflatten(0, (len(views), len(held)))
        soft = reference[take].softmax(-1)
        before_ce, after_ce = (core.heldout_cross_entropy(soft, logits) for logits in (baseline[:, take], after))
        soft_by_group = soft.unflatten(0, (groups, HOLDOUT))
        per_group = [core.heldout_cross_entropy(soft_by_group, logits.unflatten(1, (groups, HOLDOUT)))
                     for logits in (baseline[:, take], after)]
    write(root / 'fit.json', dict(fit_identity(dataset), status='FIT_FROZEN', selection='fixed final source step',
          source_anchor=model.anchor_type, training_rows=int(training.size), source_holdout_rows=len(held),
          fit_pair_cache_seconds=cache_time, train_seconds=train_time, peak_cuda_allocated_bytes=peak,
          source_holdout_cross_entropy_before=before_ce, source_holdout_cross_entropy_after=after_ce,
          source_holdout_views=['left', 'right', 'clean'], source_holdout_group_ce_before_after=per_group,
          teacher_update_forward_packets=STEPS * len(views) * batch,
          parameters=sum(p.numel() for p in model.parameters()),
          trainable_parameters=sum(p.numel() for p in model.continuation.parameters())))


@torch.no_grad()
def predict(rt, root, model, original, source, allowed, teacher):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import lora_observations, wisig_observations

    dataset = rt['dataset']
    model.eval().requires_grad_(False)

    def wave_from(raw):
        return original.joint.as_complex(np.array(raw, copy=True))

    def classify(wave, restored):
        if restored.shape != wave.shape or restored.dtype != wave.dtype:
            raise ValueError('All choices must preserve native IQ shape and dtype')
        logits = teacher(restored)
        if logits.shape != (len(wave), swap.CLASSES[dataset]) or not bool(
                restored.isfinite().all() & logits.isfinite().all()):
            raise ValueError('Native IQ and the frozen default head must give finite results')
        return np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy()

    def decide(raw):
        wave = wave_from(raw)
        return classify(wave, core.restore(model, wave, dataset))

    source_iq = original.joint.source_io.packet_arrays(source, allowed[:2], dataset)
    batch = swap.budget.formal.source_smoke(decide, source_iq, dataset)
    for _ in range(5):
        decide(source_iq[:1])
    times = []
    for _ in range(12):
        torch.cuda.synchronize()
        begin = monotonic()
        decide(source_iq[:1])
        torch.cuda.synchronize()
        times.append(1000 * (monotonic() - begin))
    write(root / 'source-b1.json', dict(batch=batch, median_ms=float(np.median(times)), p95_ms=float(np.quantile(times, .95)),
                                       scope='one native source packet through recovery and original default head'))

    fixed = panel(rt, dataset)
    write(root / 'panel.json', fixed)
    if dataset == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf
        views = lora_observations(rt, fixed, w24_joint_pamf, batch_size=batch, views=VIEWS[dataset])
    else:
        views = ((view, (iq[i:i + batch] for i in range(0, len(iq), batch)))
                 for view, iq in wisig_observations(rt, fixed, views=VIEWS[dataset]))
    output = {}
    for view, batches in views:
        decisions = {arm: [] for arm in ARMS}
        for raw in batches:
            wave = wave_from(raw)
            observation, action = model.observe(wave)
            state = model.describe(observation, action)
            proposal = model.proposal(state)
            restored = (state.parent, *(model.readout(state, action, proposal, mode=mode)
                        for mode in ('current', 'coarse', 'without_projection')), observation.anchor)
            for arm, iq in zip(ARMS, restored, strict=True):
                decisions[arm].append(classify(wave, iq))
        output.update({f'{view}__{arm}': np.concatenate(rows) for arm, rows in decisions.items()})
        print('CG_CONTINUATION_VIEW', dataset, view, fixed['count'], flush=True)
    core.validate(output, dataset, counts=COUNTS, arm_names=ARMS, views=VIEWS)
    with (root / 'predictions.npz').open('xb') as stream:
        np.savez_compressed(stream, **output)
    write(root / 'screen-frozen.json', dict(run_id=RUN, dataset=dataset, count=fixed['count'], arms=list(ARMS),
          views=list(VIEWS[dataset]), status='PREDICTIONS_FROZEN', target_truth_read=False, target_fitting=False))


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the one registered physical GPU')
    numerical_policy()
    torch.manual_seed(SEEDS[dataset])
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    original, source, allowed, inherited, teacher = swap.budget.BASE.bind_source(rt)
    proof, weights = swap.budget.formal.fit_state(rt)
    device = swap.budget.BASE.DEVICE
    short = TrustedStageRecovery(inherited, proof['source_anchor']).to(device).eval()
    short.load_state_dict(weights, strict=True)
    short.requires_grad_(False)
    model = ContinuationIncrement(short).to(device).eval()
    del weights, short, inherited
    model.priors.load_state_dict(joint.retention.load_parent(rt, dataset), strict=True)
    fit(rt, root, model, teacher, allowed)
    model.continuation.load_state_dict(torch.load(root / 'continuation.pt', map_location=device, weights_only=True), strict=True)
    predict(rt, root, model, original, source, allowed, teacher)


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
        raise ValueError('Independent CPU scoring requires an unused output')
    side = args.dataset
    fixed, arms = frozen(args.screen, side)
    frozen(args.other_screen, 'wisig' if side == 'lora' else 'lora')
    candidate = arms.pop('candidate')
    arms['short_1200'] = swap.archived(args.short, side, fixed, swap.budget.short.RUNS[side], views=VIEWS[side])
    if side == 'lora':
        result = scoring.score_lora(args, fixed, candidate, additional=arms, summarize=summarize, views=VIEWS[side])
    else:
        result = scoring.score_wisig(args, fixed, candidate, additional=arms, summarize=summarize,
                                     verify_receiver=True, views=VIEWS[side])
    write(args.output, result)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage_run import RUNS as cache

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    dependencies = [releases / (core.RUN + '-release'), runs / REFERENCE, target,
                    releases / (swap.budget.BASE.FORMAL_PARENT + '-release'),
                    runs / joint.PRIORITY_RX / 'lora' / RX['lora'] / 'positions.npy']
    dependencies.extend(runs / entry.RUN / 'wisig' for entry in WISIG_HISTORY)
    for side in swap.DATASETS:
        dependencies.extend((runs / core.RUN / side, runs / swap.budget.short.RUNS[side],
                             runs / swap.budget.BASE.PARENT / side, runs / swap.budget.BASE.CACHE / side, runs / cache[side]))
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
    upload = sub.add_parser('publish')
    for key in ('repo', 'output', 'context', 'ssh-config'):
        upload.add_argument('--' + key, type=Path, required=True)
    audit = sub.add_parser('score')
    audit.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for key in ('screen', 'other-screen', 'short', 'output', 'project', 'dataset-root', 'control-root', 'historical-root'):
        audit.add_argument('--' + key, type=Path, required=key in ('screen', 'other-screen', 'short', 'output'))
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
    elif args.action == 'score':
        score(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong CG continuation runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
