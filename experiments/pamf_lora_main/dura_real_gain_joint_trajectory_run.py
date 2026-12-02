"""Fit the jointly distilled native DURA and score fixed worst-receiver panels."""

import argparse
import os
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, tensor, write
from experiments.pamf_lora_main import dura_real_gain_colored_evidence_run as previous
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as source_coverage
from experiments.pamf_lora_main.dura_real_gain_joint_trajectory import JointTrajectoryDura, References
from experiments.pamf_lora_main.dura_real_gain_local_phase import aligned_source_error
from experiments.pamf_lora_main.dura_real_gain_observation_increment import TRUST_BUFFERS
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.dura_real_gain_waveform_trajectory_run import target_batches
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-joint-trajectory-s2026122781-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_joint_trajectory_run'
core, swap, coverage = previous.core, previous.swap, previous.coverage
RX = dict(lora='n210_3', wisig='14-7')
COUNTS, VIEWS = previous.COUNTS, previous.VIEWS
SEEDS = dict(lora=2026122781, wisig=2026122789)
FIT_SEEDS = dict(lora=2026122791, wisig=2026122799)
STEPS, RESERVE = 2800, 32
BATCH = dict(lora=4, wisig=24)
WISIG_HISTORY = (*previous.WISIG_HISTORY, previous)
EXCLUSIONS = dict(lora=[], wisig=[entry.RUN for entry in WISIG_HISTORY])
ARMS = ('first', 'candidate', 'strong_anchor', 'gain_disabled', 'without_final_protection')


def panel(rt, dataset):
    runs = Path(rt['project']) / 'runs'
    fixed = dict(run_id=RUN, dataset=dataset, receiver=RX[dataset], count=COUNTS[dataset],
                 seed=SEEDS[dataset], status='FIXED_BEFORE_PREDICTION', historic_exposure=True,
                 excluded_panels=EXCLUSIONS[dataset])
    if dataset == 'lora':
        archived, _ = core.frozen(runs / core.RUN / dataset, dataset)
        if (archived['receiver'], archived['count']) != (RX[dataset], COUNTS[dataset]):
            raise ValueError('Expected the fixed historical worst-low-urban LoRa development panel')
        return dict(fixed, blind_order_indices=archived['blind_order_indices'], replayed_panel=core.RUN)

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    used = []
    for entry in WISIG_HISTORY:
        old, _ = entry.frozen(runs / entry.RUN / dataset, dataset)
        rows = old['reference_indices']
        if ids[rows].tolist() != old['physical_ids']:
            raise ValueError('The earlier WiSig physical panel differs from the frozen reference')
        used.extend(rows)
    pool = receiver_indices(ids, swap.WISIG_RX_INDEX)
    available = np.setdiff1d(pool, used)
    if len(pool) != 24000 or len(available) != 10800:
        raise ValueError('Expected the 14-7 complement of the eleven named historical panels')
    rows = np.random.default_rng(SEEDS[dataset]).choice(available, COUNTS[dataset], replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(),
                receiver_index=swap.WISIG_RX_INDEX)


def fit_identity(dataset):
    return dict(core.fit_identity(dataset), run_id=RUN, seed=FIT_SEEDS[dataset], steps=STEPS,
                evaluation_seed=SEEDS[dataset], r02_r07_joint=True, full_width_two_priors=True,
                stage_teacher='native_real_gain' if dataset == 'lora' else 'native_r17_last_two')


def fit_objective(stages, logits, clean, clean_logits, baseline, ref, balance):
    losses = [core.training_loss(wave, scores, clean_logits, baseline, clean, ref.anchor, balance,
                                 paired_error=aligned_source_error(wave, clean, ref.anchor))
              for wave, scores in zip(stages, logits, strict=True)]
    weight = (clean_logits.softmax(-1) * baseline[:2].softmax(-1)).sum(-1)
    strength = .10 + .90 * weight
    guides = (ref.first_guide[:2], ref.anchor[:2])
    power = clean.abs().square().mean(-1).clamp_min(1e-7)
    errors = [((wave[:2] - target).abs().square().mean(-1) / power * strength).mean()
              for wave, target in zip(stages, guides, strict=True)]
    return .35 * (losses[0] + .15 * errors[0]) + .65 * (losses[1] + .15 * errors[1])


def readouts(model, context, references):
    return model.readouts(context, references)


def trainable_components(model):
    return {'coarse': model.coarse, 'estimator': model.estimator, 'gain': model.gain}


def smoke(model, raw, labels, teacher, dataset):
    context = model.context(raw)
    ref = model.references(raw)
    with torch.no_grad():
        expected = (model.source.original.physical(raw)[0] if dataset == 'wisig'
                    else model.source.original.packet(raw)[0])
        torch.testing.assert_close(ref.anchor, expected, rtol=0., atol=3e-6)
        protected = ref._replace(strength=torch.zeros_like(ref.strength))
        for wave in model.stages(context, protected)[:2]:
            torch.testing.assert_close(wave, expected, atol=3e-6, rtol=0.)
        native = core.restore(model, raw, dataset, readout=True)
        if any(not bool(value.isfinite().all()) for value in native):
            raise ValueError('All native no-query readouts must be finite')
    open_ref = ref._replace(strength=torch.ones_like(ref.strength))
    first, final, _ = model.stages(context, open_ref)
    target = labels.softmax(-1)
    scores = teacher(torch.cat((first, final))).unflatten(0, (2, len(raw)))
    loss = -(target * scores.log_softmax(-1)).sum(-1).mean()
    probes = (model.coarse.temporal.out.bias, model.estimator.global_head.bias,
              *(p.out.bias for p in model.priors), model.gain.net[-1].bias)
    if any(not bool(g.isfinite().all() & (g.abs().sum() > 0.)) for g in torch.autograd.grad(loss, probes)):
        raise ValueError('Native R02, R07, two priors and real gain require a real-source gradient')
    print('JOINT_TRAJECTORY_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)


@torch.no_grad()
def prepare(model, views, teacher, dataset, storage, device):
    cached, default_scores = [], []
    for view in views:
        for chunk in view.split(core.CACHE_BATCH[dataset]):
            ref = model.references(chunk.to(device))
            cached.append(References(*(a.to(storage) for a in ref)))
            default_scores.append(teacher(ref.anchor))
    refs = References(*(torch.cat(items) for items in zip(*cached, strict=True)))
    logits = torch.cat(default_scores).unflatten(0, (len(views), len(views[0])))
    return refs, logits


@torch.no_grad()
def holdout(model, waves, refs, baseline, labels, group_names, dataset, device, teacher):
    scores = []
    for view, prior in zip(waves, refs, strict=True):
        outputs = []
        indices = torch.arange(len(view), device=view.device)
        for rows in indices.split(core.CACHE_BATCH[dataset]):
            output = model.stages(model.context(view[rows].to(device)), prior.take(rows, device))[1]
            outputs.append(teacher(output))
        scores.append(torch.cat(outputs))
    candidate = torch.stack(scores)
    before = -(labels.softmax(-1) * baseline.log_softmax(-1)).sum(-1)
    after = -(labels.softmax(-1) * candidate.log_softmax(-1)).sum(-1)
    group_before = before.unflatten(1, (len(group_names), RESERVE)).mean(-1).t().tolist()
    group_after = after.unflatten(1, (len(group_names), RESERVE)).mean(-1).t().tolist()
    by_group = {str(name): {'before': a, 'after': b, 'physical_packets': RESERVE}
                for name, a, b in zip(group_names, group_before, group_after, strict=True)}
    return before.mean(1).tolist(), after.mean(1).tolist(), by_group


def fit(rt, root, model, source, teacher, allowed):
    dataset, device = rt['dataset'], swap.budget.BASE.DEVICE
    storage = 'cpu' if dataset == 'lora' else device
    rng = np.random.default_rng(FIT_SEEDS[dataset])
    views, reference, training, reserved = core.previous.source_pairs(
        rt, dataset, allowed, None, storage, rng, per_group=coverage.PER_SESSION[dataset], reserve=RESERVE)
    if reference is not None:
        raise ValueError('Clean distribution must come from this bound source default head')
    with torch.no_grad():
        clean_logits = torch.cat([teacher(chunk.to(device)) for chunk in views[2].split(core.CACHE_BATCH[dataset])])
    smoke(model, views[0][:2].to(device), clean_logits[:2], teacher, dataset)
    _, names = source_coverage.source_domains(rt, source)
    if len(names) != len(training):
        raise ValueError('Held-out source groups must match the physical cache')
    torch.cuda.reset_peak_memory_stats()
    begin = monotonic()
    refs, baseline = prepare(model, views, teacher, dataset, storage, device)
    offsets = torch.arange(len(views), device=storage)[:, None] * len(clean_logits)
    batch = BATCH[dataset]
    schedule = tensor(training.reshape(-1)[source_coverage.balanced_schedule(*training.shape, STEPS, batch, rng)], storage)
    train_rows = tensor(training.reshape(-1), device)
    balance = clean_logits[train_rows].softmax(-1).mean(0).clamp_min(.01).rsqrt()
    torch.cuda.synchronize()
    cache_seconds = monotonic() - begin
    begin = monotonic()
    components = trainable_components(model)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{'params': (*model.coarse.parameters(), *model.estimator.parameters()), 'lr': .00008},
         {'params': model.priors.parameters(), 'lr': .0002},
         {'params': model.gain.parameters(), 'lr': .0005}], weight_decay=.01, foreach=True)
    for step, indices in enumerate(schedule, start=1):
        selection = indices.to(device)
        raw = torch.cat([view[indices].to(device) for view in views])
        ref = refs.take((offsets + indices).flatten(), device)
        first, final, _ = model.stages(model.context(raw), ref)
        shape = (len(views), len(indices))
        logits = teacher(torch.cat((first, final))).unflatten(0, (2, *shape))
        stage_iq = tuple(w.unflatten(0, shape) for w in (first, final))
        reference = References(*(v.unflatten(0, shape) for v in ref))
        loss = fit_objective(stage_iq, logits, views[2][indices].to(device), clean_logits[selection],
                             baseline[:, selection], reference, balance)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 80 == 0:
            print('JOINT_TRAJECTORY_FIT', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    seconds, peak = monotonic() - begin, torch.cuda.max_memory_allocated()
    for name, state in (('priors', model.priors.state_dict()),
                        ('context', {k: v.state_dict() for k, v in components.items()})):
        with (root / f'{name}.pt').open('xb') as stream:
            torch.save(state, stream)
    print('JOINT_TRAJECTORY_WEIGHTS_SAVED', dataset, STEPS, flush=True)
    indices = tensor(reserved, storage)
    held_refs = tuple(refs.take(rows, storage) for rows in offsets + indices)
    held_views = tuple(view[indices] for view in views)
    before, after, by_group = holdout(model, held_views, held_refs, baseline[:, indices.to(device)],
                                     clean_logits[indices.to(device)], names, dataset, device, teacher)
    write(root / 'fit.json', dict(fit_identity(dataset), status='FIT_FROZEN', selection='fixed final source step',
          source_anchor=model.source.anchor, training_rows=int(training.size), source_holdout_rows=len(reserved),
          fit_pair_cache_seconds=cache_seconds, train_seconds=seconds, peak_cuda_allocated_bytes=peak,
          source_holdout_views=['left','right','clean'], source_holdout_cross_entropy_before=before,
          source_holdout_cross_entropy_after=after, source_holdout_by_group=by_group,
          teacher_update_forward_packets=2 * STEPS * batch * len(views), parameters=sum(p.numel() for p in model.parameters()),
          trainable_parameters=sum(p.numel() for p in parameters)))


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected one preregistered physical GPU')
    numerical_policy()
    torch.manual_seed(FIT_SEEDS[dataset])
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    original, source, allowed, inherited, teacher = swap.budget.BASE.bind_source(rt)
    proof, weights = swap.budget.formal.fit_state(rt)
    device = swap.budget.BASE.DEVICE
    trusted = TrustedStageRecovery(inherited, proof['source_anchor']).to(device).eval()
    with torch.no_grad():
        for name in TRUST_BUFFERS:
            getattr(trusted, name).copy_(weights[name])
    model = JointTrajectoryDura(trusted).to(device).eval()
    del weights, inherited
    fit(rt, root, model, source, teacher, allowed)
    fitted_context = torch.load(root / 'context.pt', map_location=device, weights_only=True)
    for name, module in trainable_components(model).items():
        module.load_state_dict(fitted_context[name], strict=True)
    core.predict(rt, root, model, original, source, teacher, allowed, panel_builder=panel, counts=COUNTS,
                 arm_names=ARMS, views=VIEWS, target_loader=target_batches, arm_readouts=readouts)


def frozen(root, dataset):
    fixed, predictions = core.frozen(root, dataset, run_id=RUN, counts=COUNTS, arm_names=ARMS, seeds=SEEDS,
                                     fit_contract=fit_identity, excluded_panels=EXCLUSIONS, receivers=RX, views=VIEWS)
    if dataset == 'lora' and fixed.get('replayed_panel') != core.RUN:
        raise ValueError('Missing the predeclared historical LoRa panel identity')
    return fixed, predictions


def summarize(dataset, predictions, labels, *, receiver, seed):
    result = previous.summarize(dataset, predictions, labels, receiver=receiver, seed=seed)
    result['run_id'] = RUN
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
        outcome = scoring.score_lora(args, fixed, candidate, additional=arms, summarize=summarize, views=VIEWS[side])
    else:
        outcome = scoring.score_wisig(args, fixed, candidate, additional=arms, summarize=summarize,
                                      verify_receiver=True, views=VIEWS[side])
    write(args.output, outcome)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    dependencies = [runs / REFERENCE, target, releases / (swap.budget.BASE.FORMAL_PARENT + '-release')]
    dependencies.extend(runs / entry.RUN / 'wisig' for entry in WISIG_HISTORY)
    for side in swap.DATASETS:
        dependencies.extend((runs / core.RUN / side, runs / swap.budget.short.RUNS[side],
                             runs / swap.budget.BASE.PARENT / side, runs / swap.budget.BASE.CACHE / side,
                             runs / coverage.RUNS[side]))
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
            raise ValueError('Wrong joint trajectory runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
