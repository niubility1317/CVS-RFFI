"""Train an additional spectral correction with a fixed two-stage recovery."""

import argparse
import os
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, tensor, write
from experiments.pamf_lora_main import dura_real_gain_observation_action_run as joint
from experiments.pamf_lora_main.dura_real_gain_frozen_time_frequency import (
    FrozenTimeFrequencyIncrement, SpectralContext, residual_consistency,
)
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-frozen-time-frequency-s2026122561-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_frozen_time_frequency_run'
core, swap = joint.core, joint.swap
RX, VIEWS = joint.RX, joint.VIEWS
COUNTS = {'lora': 720, 'wisig': 1200}
SEEDS = {'lora': 2026122561, 'wisig': 2026122569}
EXCLUSIONS = {side: [*joint.EXCLUSIONS[side], joint.RUN] for side in swap.DATASETS}
ARMS = ('increment_parent', 'candidate', 'observation_anchor')
STEPS, PER_GROUP, HOLDOUT, LR = 800, 192, 32, .001


def panel(rt, dataset):
    seed, count = SEEDS[dataset], COUNTS[dataset]
    rng = np.random.default_rng(seed)
    runs = Path(rt['project']) / 'runs'
    old, _ = joint.frozen(runs / joint.RUN / dataset, dataset)
    fixed = dict(run_id=RUN, status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                 count=count, seed=seed, historic_exposure=True, excluded_panels=EXCLUSIONS[dataset])
    if dataset == 'lora':
        prior = runs / joint.PRIORITY_RX / 'lora'
        marker = read(prior / 'predictions-frozen.json')
        if (marker.get('status'), marker.get('code_commit'), marker.get('truth_read')) != (
                'PRIORITY_RX_PREDICTIONS_FROZEN', joint.PRIORITY_COMMIT, False) or RX[dataset] not in marker['members']:
            raise ValueError('Expected the registered blind Pluto-2 priority panel')
        used = np.load(prior / RX[dataset] / 'positions.npy', allow_pickle=False)
        available = np.setdiff1d(np.arange(2000), np.concatenate((used, old['blind_order_indices'])))
        if used.shape != (480,) or len(available) != count:
            raise ValueError('Expected all 720 remaining Pluto-2 positions')
        return dict(fixed, blind_order_indices=rng.permutation(available).tolist())

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    registered = ((swap.RUN, swap.frozen), (joint.retention.terminal.RUN, joint.retention.terminal.frozen),
                  (core.RUN, core.frozen), (joint.retention.RUN, joint.retention.frozen))
    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    past = [old, *(freeze(runs / run / dataset, dataset)[0] for run, freeze in registered)]
    used = []
    for record in past:
        rows = record['reference_indices']
        if ids[rows].tolist() != record['physical_ids']:
            raise ValueError('Previously frozen WiSig IDs no longer match the same packet order')
        used.extend(rows)
    available = np.setdiff1d(receiver_indices(ids, swap.WISIG_RX_INDEX), used)
    if len(available) != 18000:
        raise ValueError('Expected the complement of five earlier fixed WiSig panels')
    rows = rng.choice(available, count, replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(), receiver_index=swap.WISIG_RX_INDEX)


def fit_identity(dataset):
    return dict(core.fit_identity(dataset), run_id=RUN, seed=SEEDS[dataset], steps=STEPS,
                frozen_parent=core.RUN, frozen_parent_commit=joint.retention.PARENT_COMMIT, spectral_only=True)


@torch.no_grad()
def cache_parent(model, views, teacher, dataset):
    facts, scores = [], []
    for view in views:
        for block in view.split(core.CACHE_BATCH[dataset]):
            desc = model.describe(*model.observe(block))
            facts.append(desc)
            scores.append(teacher(desc.parent))
    full = SpectralContext(*(torch.cat(values) for values in zip(*facts, strict=True)))
    return full, torch.cat(scores).unflatten(0, (len(views), len(views[0])))


def fit(rt, root, model, teacher, allowed, locked):
    dataset, device = rt['dataset'], swap.budget.BASE.DEVICE
    rng = np.random.default_rng(SEEDS[dataset])
    views, reference, training, held = core.previous.source_pairs(rt, dataset, allowed, teacher, device, rng,
                                                                per_group=PER_GROUP, reserve=HOLDOUT)
    source_sample = views[0][:2]
    with torch.no_grad():
        x = model.describe(*model.observe(source_sample))
        torch.testing.assert_close(core.restore(model, source_sample, dataset), x.parent, atol=0., rtol=0.)
    logits = teacher(model.correct(x)).log_softmax(-1)
    loss = -(reference[:2].softmax(-1) * logits).sum(-1).mean()
    gradient, = torch.autograd.grad(loss, model.spectral[-1].bias)
    if not bool(gradient.isfinite().all()) or not bool(gradient.abs().sum() > 0):
        raise ValueError('Real source frozen default-head smoke requires a finite nonzero time-frequency gradient')
    print('FROZEN_TIME_FREQUENCY_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)

    from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage import balanced_schedule

    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    cache, baseline = cache_parent(model, views, teacher, dataset)
    shape = (len(views), core.BATCH[dataset])
    offsets = len(reference) * torch.arange(shape[0], device=device)[:, None]
    groups, per = training.shape
    schedule = tensor(training.reshape(-1)[balanced_schedule(groups, per, STEPS, shape[1], rng)], device)
    idx = tensor(training.reshape(-1), device)
    balance = reference[idx].softmax(-1).mean(0).clamp_min(.01).rsqrt()
    torch.cuda.synchronize()
    cache_time = monotonic() - start
    start = monotonic()
    optim = torch.optim.AdamW(model.spectral.parameters(), lr=LR, weight_decay=.01)
    for step, positions in enumerate(schedule, start=1):
        current = cache.take((offsets + positions).flatten())
        restored = model.correct(current)
        scores = teacher(restored).unflatten(0, shape)
        loss = core.training_loss(restored.unflatten(0, shape), scores, reference[positions], baseline[:, positions],
                                  views[2][positions], current.parent.unflatten(0, shape), balance)
        clean = -(reference[positions].softmax(-1) * scores[2].log_softmax(-1)).sum(-1).mean()
        loss = loss + .20 * clean + residual_consistency(current, restored)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.spectral.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        if step == 1 or step % 80 == 0:
            print('FROZEN_TIME_FREQUENCY_FIT', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    train_time, peak = monotonic() - start, torch.cuda.max_memory_allocated()
    for filename, value in (('spectral.pt', model.spectral.state_dict()), ('priors.pt', locked)):
        with (root / filename).open('xb') as stream:
            torch.save(value, stream)
    print('FROZEN_TIME_FREQUENCY_WEIGHTS_SAVED', dataset, STEPS, flush=True)

    take = tensor(held, device)
    with torch.no_grad():
        after = torch.stack([torch.cat([teacher(core.restore(model, block, dataset))
                                       for block in view[take].split(core.CACHE_BATCH[dataset])]) for view in views])
        soft = reference[take].softmax(-1)
        base_loss, trained_loss = (core.heldout_cross_entropy(soft, a) for a in (baseline[:, take], after))
    write(root / 'fit.json', dict(fit_identity(dataset), status='FIT_FROZEN', selection='fixed final source step',
          source_anchor=model.anchor_type, training_rows=int(training.size), source_holdout_rows=len(held),
          fit_pair_cache_seconds=cache_time, train_seconds=train_time, peak_cuda_allocated_bytes=peak,
          source_holdout_cross_entropy_before=base_loss, source_holdout_cross_entropy_after=trained_loss,
          source_holdout_views=['left','right','clean'], teacher_update_forward_packets=STEPS*shape[0]*shape[1],
          parameters=sum(p.numel() for p in model.parameters()), trainable_parameters=sum(p.numel() for p in model.spectral.parameters())))


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('The worker must use its one assigned physical GPU')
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
    model = FrozenTimeFrequencyIncrement(short).to(device).eval()
    del weights, short, inherited
    locked = joint.retention.load_parent(rt, dataset)
    model.priors.load_state_dict(locked, strict=True)
    fit(rt, root, model, teacher, allowed, locked)
    model.spectral.load_state_dict(torch.load(root / 'spectral.pt', weights_only=True, map_location=device), strict=True)
    core.predict(rt, root, model, original, source, teacher, allowed, panel_builder=panel, counts=COUNTS, arm_names=ARMS)


def frozen(root, dataset):
    return core.frozen(root, dataset, run_id=RUN, counts=COUNTS, arm_names=ARMS, seeds=SEEDS,
                       fit_contract=fit_identity, excluded_panels=EXCLUSIONS, receivers=RX)


def summarize(dataset, predictions, labels, *, receiver, seed):
    result = core.previous.summarize(dataset, predictions, labels, receiver=receiver, seed=seed)
    result['run_id'] = RUN
    result['tx_accuracy'] = {}
    strong = 'real_gain' if dataset == 'lora' else 'dura'
    for view in VIEWS[dataset]:
        keys = ('candidate', 'increment_parent', strong)
        hit = {k: predictions[k][view] == labels for k in keys}
        groups = {}
        for tx in np.unique(labels):
            rows = labels == tx
            groups[str(tx)] = dict(count=int(rows.sum()), correct={k:int((rows & hit[k]).sum()) for k in keys})
        result['tx_accuracy'][view] = groups
    return result


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('An independent CPU scorer and an unused output are required')
    dataset = args.dataset
    fixed, arms = frozen(args.screen, dataset)
    frozen(args.other_screen, 'wisig' if dataset == 'lora' else 'lora')
    candidate = arms.pop('candidate')
    arms['short_1200'] = swap.archived(args.short, dataset, fixed, swap.budget.short.RUNS[dataset], views=VIEWS[dataset])
    if dataset == 'lora':
        result = scoring.score_lora(args, fixed, candidate, additional=arms, summarize=summarize)
    else:
        result = scoring.score_wisig(args, fixed, candidate, additional=arms, summarize=summarize,
                                     verify_receiver=True, views=VIEWS[dataset])
    write(args.output, result)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage_run import RUNS as cache

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    dependencies = [runs / core.RUN, releases / (core.RUN + '-release'), runs / joint.RUN, runs / joint.retention.RUN,
                    runs / joint.retention.terminal.RUN, runs / swap.RUN / 'wisig', runs / REFERENCE, target,
                    runs / joint.PRIORITY_RX / 'lora' / RX['lora'] / 'positions.npy',
                    releases / (swap.budget.BASE.FORMAL_PARENT + '-release')]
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
    w = sub.add_parser('worker')
    w.add_argument('runtime', type=Path)
    w.add_argument('dataset', choices=swap.DATASETS)
    w.add_argument('gpu', type=int, choices=swap.budget.GPU_PRIORITY)
    upload = sub.add_parser('publish')
    for key in ('repo','output','context','ssh-config'):
        upload.add_argument('--'+key, type=Path, required=True)
    audit = sub.add_parser('score')
    audit.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for key in ('screen','other-screen','short','output','project','dataset-root','control-root','historical-root'):
        audit.add_argument('--'+key, type=Path, required=key in ('screen','other-screen','short','output'))
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
    elif args.action == 'score':
        score(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong frozen time-frequency increment runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
