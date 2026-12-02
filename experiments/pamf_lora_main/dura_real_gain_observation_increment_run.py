"""Fit neutral two-stage priors and screen held packet rows with frozen heads."""

import argparse
import os
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import NamedTuple

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, tensor, write
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import dura_real_gain_terminal_blend_run as previous
from experiments.pamf_lora_main.dura_real_gain_observation_increment import Observation, ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.publish import release, release_commit
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


RUN = '20261202-phase1-unified-r17-observation-increment-s2026122441-r02'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_observation_increment_run'
DIAGNOSTIC = '20261202-phase1-unified-r17-stage-readout-s2026122411-r02'
swap = previous.swap
RX, VIEWS = previous.RX, previous.VIEWS
SEEDS = {'lora': 2026122441, 'wisig': 2026122449}
SOURCE_PER_GROUP, SOURCE_RESERVE, STEPS = 160, 32, 960
BATCH = {'lora': 4, 'wisig': 12}
CACHE_BATCH = {'lora': 16, 'wisig': 128}
ARMS = ('first', 'candidate', 'observation_anchor')


class SourceBudget(NamedTuple):
    seed: int
    steps: int
    batch: int
    per_group: int
    reserve: int
    learning_rate: float


def panel(rt, dataset):
    seed, count = SEEDS[dataset], swap.COUNTS[dataset]
    rng = np.random.default_rng(seed)
    fixed = dict(run_id=RUN, status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                 count=count, seed=seed, historic_exposure=True)
    runs = Path(rt['project']) / 'runs'
    prior, _ = previous.frozen(runs / previous.RUN / dataset, dataset)
    if dataset == 'lora':
        available = np.setdiff1d(np.arange(2000), prior['blind_order_indices'])
        if len(available) != 1200:
            raise ValueError('Expected the fixed complement of the earlier n210_3 panel')
        return dict(fixed, blind_order_indices=rng.choice(available, count, replace=False).tolist(),
                    excluded_panels=[previous.RUN])

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    other, _ = swap.frozen(runs / swap.RUN / 'wisig', 'wisig')
    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    for record in (prior, other):
        if ids[record['reference_indices']].tolist() != record['physical_ids']:
            raise ValueError('Earlier 14-7 panels must match the current opaque row order')
    excluded = np.concatenate([prior['reference_indices'], other['reference_indices']])
    available = np.setdiff1d(receiver_indices(ids, swap.WISIG_RX_INDEX), excluded)
    if len(available) != 21600:
        raise ValueError('Expected the complement of both disjoint 14-7 diagnostics')
    rows = rng.choice(available, count, replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(), receiver_index=swap.WISIG_RX_INDEX,
                excluded_panels=[swap.RUN, previous.RUN])


def fit_identity(dataset):
    return dict(run_id=RUN, dataset=dataset, seed=SEEDS[dataset], steps=STEPS, source_only=True,
                target_read=False, hard_pseudo_labels=0, source_tx_truth=0, source_V_reads=0)


def restore(model, raw, dataset, *, readout=False):
    native = pair(raw) if dataset == 'wisig' else raw
    value = model(native, readout=readout)
    stages = value if readout else (value,)
    if any(s.shape != native.shape or s.dtype != native.dtype for s in stages):
        raise ValueError('The native IQ interface must remain shape and dtype preserving')
    if dataset == 'wisig':
        stages = tuple(complex_iq(s) for s in stages)
    return stages if readout else stages[0]


def refine_cached(model, context):
    return model.refine(context, Action(context.kernel, context.main, context.image))


@torch.no_grad()
def cache_front_end(model, views, teacher, dataset, *, cache_on_cpu=False):
    contexts, logits = [], []
    for view in views:
        for block in view.split(CACHE_BATCH[dataset]):
            observation, _ = model.observe(block)
            contexts.append(Observation(*(field.cpu() for field in observation)) if cache_on_cpu else observation)
            logits.append(teacher(observation.anchor))
    saved = Observation(*(torch.cat(fields) for fields in zip(*contexts, strict=True)))
    return saved, torch.cat(logits).unflatten(0, (len(views), len(views[0])))


def training_loss(recovered, logits, teacher_clean, baseline, clean_iq, anchor, class_balance, *, paired_error=None):
    soft = teacher_clean.softmax(-1)
    before = -(soft * baseline.log_softmax(-1)).sum(-1)
    agreement = (soft * baseline.softmax(-1)).sum(-1)
    current = -(soft * logits.log_softmax(-1)).sum(-1)
    excess = (current - before).relu()
    weight = (soft * class_balance).sum(-1)
    weight = weight / weight.mean()
    clean_power = clean_iq.abs().square().mean(-1).clamp_min(1e-8)
    paired = ((recovered[:2] - clean_iq).abs().square().mean(-1) / clean_power
              if paired_error is None else paired_error)
    clean_edit = (recovered[2] - anchor[2]).abs().square().mean(-1) / clean_power
    return ((weight * (current[:2] + 3. * agreement[:2] * excess[:2] + .25 * paired)).mean()
            + 4. * excess[2].mean() + .50 * clean_edit.mean())


def heldout_cross_entropy(soft_reference, logits):
    per_packet = -(soft_reference * logits.log_softmax(-1)).sum(-1)
    return per_packet.mean(-1).tolist()


def source_smoke(model, source, sample, clean_logits, teacher, dataset, *, atol=0.):
    with torch.no_grad():
        local, scale, observed, coarse, action, variance = source.observation(sample)
        center = complex_iq(coarse)
        baseline = local if dataset == 'lora' else scale * weighted_map(action, observed, center, variance,
                                                                       steps=2, initial=center)
        for waveform in restore(model, sample, dataset, readout=True):
            torch.testing.assert_close(waveform, baseline, atol=atol, rtol=0)
        cached, original_action = model.observe(sample)
        direct = model.refine(cached, original_action)
        for a, b in zip(direct, refine_cached(model, cached), strict=True):
            torch.testing.assert_close(a, b, atol=atol, rtol=0)
    output = restore(model, sample, dataset, readout=True)
    penalty = torch.stack([-(clean_logits.softmax(-1) * teacher(w).log_softmax(-1)).sum(-1).mean()
                           for w in output[:2]]).mean()
    heads = [p.temporal.out.bias for p in model.priors]
    gradients = torch.autograd.grad(penalty, heads)
    if any(not bool(g.isfinite().all()) or g.abs().sum().item() == 0. for g in gradients):
        raise ValueError('Each source-only stage must produce a finite nonzero receiver-head gradient')
    print('OBSERVATION_INCREMENT_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)


def fit(rt, root, model, source, teacher, allowed, *, budget=None, warm_start=None,
        extra_loss=None, observation_loss=None, extra_checkpoint=None, fit_contract=fit_identity,
        lock_priors=False, cache_on_cpu=False, smoke_atol=0., smoke_check=source_smoke,
        source_objective=training_loss, source_group_names=None, source_pair_loader=None):
    dataset, device = rt['dataset'], swap.budget.BASE.DEVICE
    if budget is None:
        budget = SourceBudget(SEEDS[dataset], STEPS, BATCH[dataset], SOURCE_PER_GROUP, SOURCE_RESERVE, .00075)
    rng = np.random.default_rng(budget.seed)

    def check_source(sample, references):
        smoke_check(model, source, sample[:2], references[:2], teacher, dataset, atol=smoke_atol)

    arguments = dict(per_group=budget.per_group, reserve=budget.reserve)
    if source_pair_loader is None:
        views, references, training, reserve = previous.source_pairs(
            rt, dataset, allowed, teacher, device, rng, **arguments)
    else:
        views, references, training, reserve = source_pair_loader(
            rt, dataset, allowed, teacher, device, rng, before_render=check_source, **arguments)
    if source_group_names is not None and (len(source_group_names) != len(training)
                                           or len(reserve) != len(training) * budget.reserve):
        raise ValueError('Source holdout groups must match the registered source cache')
    if source_pair_loader is None:
        check_source(views[0], references)
    if warm_start is not None:
        model.priors.load_state_dict(warm_start, strict=True)
    if lock_priors:
        if warm_start is None:
            raise ValueError('The registered prior lock requires frozen source-final weights')
        model.priors.requires_grad_(False)
    from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage import balanced_schedule

    begin = monotonic()
    torch.cuda.reset_peak_memory_stats()
    contexts, baseline = cache_front_end(model, views, teacher, dataset, cache_on_cpu=cache_on_cpu)
    count, offsets = len(references), torch.arange(len(views), device=contexts.observed.device)
    offsets = offsets[:, None] * count
    train_indices = tensor(training.reshape(-1), device)
    class_balance = references[train_indices].softmax(-1).mean(0).clamp_min(.01).rsqrt()
    groups, per = training.shape
    schedule = tensor(training.reshape(-1)[balanced_schedule(groups, per, budget.steps, budget.batch, rng)],
                      contexts.observed.device)
    torch.cuda.synchronize()
    cache_seconds = monotonic() - begin
    begin = monotonic()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(parameters, lr=budget.learning_rate, weight_decay=.01)
    for step, rows in enumerate(schedule, start=1):
        context = contexts.take((offsets + rows).flatten())
        if cache_on_cpu:
            context = Observation(*(field.to(device) for field in context))
        selection = rows.to(device)
        first, final, anchor = refine_cached(model, context)
        shape = (len(views), len(selection))
        logits = teacher(torch.cat((first, final))).unflatten(0, (2, *shape))
        losses = [source_objective(wave.unflatten(0, shape), scores, references[selection], baseline[:, selection],
                                    views[2][selection], anchor.unflatten(0, shape), class_balance)
                  for wave, scores in zip((first, final), logits, strict=True)]
        loss = .35 * losses[0] + .65 * losses[1]
        if extra_loss is not None:
            loss = loss + extra_loss(logits, references[selection].softmax(-1), baseline[:, selection])
        if observation_loss is not None:
            loss = loss + observation_loss(model, context, views[2][selection])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optim.step()
        if step == 1 or step % 80 == 0:
            print('OBSERVATION_INCREMENT_FIT', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    train_seconds, peak = monotonic() - begin, torch.cuda.max_memory_allocated()
    if lock_priors and any(not torch.equal(value, warm_start[key]) for key, value in model.priors.state_dict().items()):
        raise ValueError('A locked prior differs from the legal source-final state')
    with (root / 'priors.pt').open('xb') as stream:
        torch.save(model.priors.state_dict(), stream)
    if extra_checkpoint is not None:
        path, auxiliary = extra_checkpoint
        with path.open('xb') as stream:
            torch.save(auxiliary.state_dict(), stream)
    print('OBSERVATION_INCREMENT_WEIGHTS_SAVED', dataset, budget.steps, flush=True)

    take = tensor(reserve, device)
    held_groups = {}
    with torch.no_grad():
        before = baseline[:, take]
        after = torch.stack([torch.cat([teacher(restore(model, block, dataset)) for block in v[take].split(CACHE_BATCH[dataset])])
                             for v in views])
        soft = references[take].softmax(-1)
        before_ce, after_ce = (heldout_cross_entropy(soft, z) for z in (before, after))
        if source_group_names is not None:
            grouped_soft = soft.unflatten(0, (len(source_group_names), budget.reserve))
            grouped = [heldout_cross_entropy(grouped_soft, z.unflatten(1, grouped_soft.shape[:2]))
                       for z in (before, after)]
            held_groups['source_holdout_by_group'] = {
                str(name): dict(before=[view[i] for view in grouped[0]], after=[view[i] for view in grouped[1]],
                                physical_packets=budget.reserve)
                for i, name in enumerate(source_group_names)}
    write(root / 'fit.json', dict(fit_contract(dataset), status='FIT_FROZEN', selection='fixed final source step',
                                   source_anchor=source.anchor, training_rows=int(training.size), source_holdout_rows=len(reserve),
                                   fit_pair_cache_seconds=cache_seconds, train_seconds=train_seconds,
                                   peak_cuda_allocated_bytes=peak, source_holdout_views=['left','right','clean'],
                                   source_holdout_cross_entropy_before=before_ce, source_holdout_cross_entropy_after=after_ce,
                                   teacher_update_forward_packets=2 * budget.steps * budget.batch * len(views),
                                   parameters=sum(p.numel() for p in model.parameters()),
                                   trainable_parameters=sum(p.numel() for p in parameters), **held_groups))


@torch.no_grad()
def predict(rt, root, model, original, source, teacher, allowed, *,
            panel_builder=panel, counts=swap.COUNTS, arm_names=ARMS, reference=None, ablation=None,
            views=VIEWS, target_loader=None, arm_readouts=None, clean_readout=None):
    dataset, device = rt['dataset'], swap.budget.BASE.DEVICE
    model.priors.load_state_dict(torch.load(root / 'priors.pt', map_location=device, weights_only=True), strict=True)
    model.eval().requires_grad_(False)

    def labels(wave):
        logits = teacher(wave)
        if logits.shape != (len(wave), swap.CLASSES[dataset]) or not bool(wave.isfinite().all() and logits.isfinite().all()):
            raise ValueError('Expected finite native output under the original default head')
        return np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy()

    def classify(batch):
        wave = original.joint.as_complex(np.array(batch, copy=True))
        if clean_readout is None:
            return labels(restore(model, wave, dataset))
        context, operator = model.observe(wave)
        ordinary = model.refine(context, operator)[1]
        return labels(clean_readout(wave, context.strength, ordinary))

    sample = original.joint.source_io.packet_arrays(source, allowed[:2], dataset)
    batch = swap.budget.formal.source_smoke(classify, sample, dataset)
    for _ in range(5):
        classify(sample[:1])
    timing = []
    for _ in range(12):
        torch.cuda.synchronize()
        start = monotonic()
        classify(sample[:1])
        torch.cuda.synchronize()
        timing.append(1000 * (monotonic() - start))
    write(root / 'source-b1.json', dict(batch=batch, median_ms=float(np.median(timing)),
                                       p95_ms=float(np.quantile(timing, .95)), scope='native IQ to original default head'))
    fixed = panel_builder(rt, dataset)
    write(root / 'panel.json', fixed)
    output = {}
    load_targets = previous.target_batches if target_loader is None else target_loader
    for v, batches in load_targets(rt, fixed, batch):
        decisions = {arm: [] for arm in arm_names}
        for raw in batches:
            wave = original.joint.as_complex(np.array(raw, copy=True))
            if reference is None and ablation is None and arm_readouts is None and clean_readout is None:
                stages = restore(model, wave, dataset, readout=True)
            else:
                context, operator = model.observe(wave)
                stages = (model.refine(context, operator) if arm_readouts is None
                          else arm_readouts(model, context, operator))
                if reference is not None:
                    stages = (*stages, reference.refine(context, operator)[1])
                if ablation is not None:
                    stages = (*stages, ablation(model, context, operator)[1])
                if clean_readout is not None:
                    ordinary = stages[1]
                    protected = clean_readout(wave, context.strength, ordinary)
                    stages = (stages[0], protected, *stages[2:], ordinary)
            if any(value.shape != wave.shape or value.dtype != wave.dtype for value in stages):
                raise ValueError('The recorded recovery arms must keep native IQ')
            for arm, restored in zip(arm_names, stages, strict=True):
                decisions[arm].append(labels(restored))
        output.update({f'{v}__{k}': np.concatenate(rows) for k, rows in decisions.items()})
        print('OBSERVATION_INCREMENT_VIEW', dataset, v, fixed['count'], flush=True)
    validate(output, dataset, counts=counts, arm_names=arm_names, views=views)
    with (root / 'predictions.npz').open('xb') as stream:
        np.savez_compressed(stream, **output)
    write(root / 'screen-frozen.json', dict(run_id=fixed['run_id'], dataset=dataset, count=fixed['count'], arms=list(arm_names),
          views=list(views[dataset]), status='PREDICTIONS_FROZEN', target_truth_read=False, target_fitting=False))


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the registered physical GPU')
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
    model = ObservationIncrement(short).to(device).eval()
    del weights, inherited
    fit(rt, root, model, short, teacher, allowed)
    del short
    predict(rt, root, model, original, source, teacher, allowed)


def validate(output, dataset, *, counts=swap.COUNTS, arm_names=ARMS, views=VIEWS):
    if set(output) != {f'{v}__{arm}' for v in views[dataset] for arm in arm_names} or any(
            arr.shape != (counts[dataset],) or arr.dtype != np.int16
            or ((arr < 0) | (arr >= swap.CLASSES[dataset])).any() for arr in output.values()):
        raise ValueError('Every registered stage must close before independent truth')


def frozen(root, dataset, *, run_id=RUN, counts=swap.COUNTS, arm_names=ARMS,
           seeds=SEEDS, fit_contract=fit_identity, excluded_panels=None, receivers=RX, views=VIEWS):
    mark, fixed, fit_proof = (read(root / f'{name}.json') for name in ('screen-frozen', 'panel', 'fit'))
    identity = dict(run_id=run_id, dataset=dataset, count=counts[dataset])
    if any(fixed.get(k) != v or mark.get(k) != v for k, v in identity.items()):
        raise ValueError('The independent stage screen identity differs')
    expected = dict(status='PREDICTIONS_FROZEN', target_truth_read=False, target_fitting=False,
                    views=list(views[dataset]), arms=list(arm_names))
    if any(mark.get(k) != v for k, v in expected.items()):
        raise ValueError('Candidate and registered stage decisions must freeze before truth')
    if excluded_panels is None:
        excluded = [previous.RUN] if dataset == 'lora' else [swap.RUN, previous.RUN]
    else:
        excluded = excluded_panels[dataset]
    if (fixed.get('status'), fixed.get('receiver'), fixed.get('seed'), fixed.get('excluded_panels')) != (
            'FIXED_BEFORE_PREDICTION', receivers[dataset], seeds[dataset], excluded):
        raise ValueError('The prespecified held screen differs')
    if dataset == 'wisig' and fixed.get('receiver_index') != swap.WISIG_RX_INDEX:
        raise ValueError('Expected the registered opaque WiSig receiver index')
    if any(fit_proof.get(k) != v for k, v in dict(fit_contract(dataset), status='FIT_FROZEN').items()):
        raise ValueError('The source fit must already be frozen')
    with np.load(root / 'predictions.npz', allow_pickle=False) as data:
        output = dict(data)
    validate(output, dataset, counts=counts, arm_names=arm_names, views=views)
    return fixed, {arm: {v: output[f'{v}__{arm}'] for v in views[dataset]} for arm in arm_names}


def summarize(dataset, predictions, labels, *, receiver, seed):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as score

    result = previous.summarize(dataset, predictions, labels, receiver=receiver, seed=seed)
    result['run_id'] = RUN
    strong = 'real_gain' if dataset == 'lora' else 'dura'
    result['first_vs_anchor'] = {v: score.paired(predictions['first'][v], predictions['observation_anchor'][v], labels, seed)
                                 for v in VIEWS[dataset]}
    result['tx_accuracy'] = {}
    for v in VIEWS[dataset]:
        candidate, comparator = (predictions[k][v] == labels for k in ('candidate', strong))
        result['tx_accuracy'][v] = {str(c): dict(count=int(part.sum()), candidate_correct=int((part & candidate).sum()),
              control_correct=int((part & comparator).sum())) for c in np.unique(labels) for part in (labels == c,)}
    return result


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scorer

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scoring requires an unused output')
    dataset = args.dataset
    fixed, arms = frozen(args.screen, dataset)
    frozen(args.other_screen, 'wisig' if dataset == 'lora' else 'lora')
    arms['short_1200'] = swap.archived(args.short, dataset, fixed, swap.budget.short.RUNS[dataset], views=VIEWS[dataset])
    candidate = arms.pop('candidate')
    if dataset == 'lora':
        result = scorer.score_lora(args, fixed, candidate, additional=arms, summarize=summarize)
    else:
        result = scorer.score_wisig(args, fixed, candidate, additional=arms, summarize=summarize, verify_receiver=True,
                                    views=VIEWS[dataset])
    write(args.output, result)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage_run import RUNS as caches

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    dependencies = [runs / previous.RUN, runs / swap.RUN / 'wisig', runs / REFERENCE, target,
                    releases / (swap.budget.BASE.FORMAL_PARENT + '-release')]
    for dataset in swap.DATASETS:
        dependencies.extend((runs / swap.budget.short.RUNS[dataset], runs / swap.budget.BASE.PARENT / dataset,
                             runs / swap.budget.BASE.CACHE / dataset, runs / caches[dataset]))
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
            raise ValueError('Wrong two-stage increment runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
