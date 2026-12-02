"""Train action-normalized DURA correction priors and score fixed native receiver panels."""

import argparse
import os
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_joint_trajectory_run as parent
from experiments.pamf_lora_main.dura_real_gain_local_phase_run import objective as phase_objective
from experiments.pamf_lora_main.dura_real_gain_relative_map import PROFILE_FIELDS, RelativeMapRecovery
from experiments.pamf_lora_main.dura_real_gain_source_dual_stage import difficult_pair_loss
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-relative-map-s2026122861-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_relative_map_run'
core, swap, coverage = parent.core, parent.swap, parent.coverage
RX, VIEWS, COUNTS = parent.RX, parent.VIEWS, parent.COUNTS
SEEDS = dict(lora=2026122861, wisig=2026122869)
FIT_SEEDS = dict(lora=2026122871, wisig=2026122879)
STEPS, HOLDOUT, LR = 3200, 32, .00065
BATCH = dict(lora=4, wisig=24)
HISTORY = (*parent.WISIG_HISTORY, parent)
EXCLUSIONS = dict(lora=[], wisig=[item.RUN for item in HISTORY])
ARMS = ('first', 'candidate', 'strong_anchor', 'gain_disabled', 'nominal_variance')


def panel(rt, dataset):
    runs = Path(rt['project'])/'runs'
    seed, count = SEEDS[dataset], COUNTS[dataset]
    fixed = dict(run_id=RUN, dataset=dataset, receiver=RX[dataset], count=count, seed=seed,
                 status='FIXED_BEFORE_PREDICTION', historic_exposure=True, excluded_panels=EXCLUSIONS[dataset])
    if dataset == 'lora':
        saved, _ = parent.frozen(runs/parent.RUN/dataset, dataset)
        return dict(fixed, blind_order_indices=saved['blind_order_indices'], replayed_panel=parent.RUN)

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    ids = np.load(runs/REFERENCE/'physical_ids.npy', allow_pickle=False)
    used = []
    for item in HISTORY:
        saved, _ = item.frozen(runs/item.RUN/dataset, dataset)
        rows = saved['reference_indices']
        if ids[rows].tolist() != saved['physical_ids']:
            raise ValueError('Historical WiSig panel does not match the frozen opaque IDs')
        used.extend(rows)
    pool = receiver_indices(ids, swap.WISIG_RX_INDEX)
    remaining = np.setdiff1d(pool, used)
    if len(pool) != 24000 or len(remaining) != 9600:
        raise ValueError('Expected the fixed 14-7 residual pool after twelve named panels')
    rows = np.random.default_rng(seed).choice(remaining, count, replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(),
                receiver_index=swap.WISIG_RX_INDEX)


def fit_identity(dataset):
    return dict(core.fit_identity(dataset), run_id=RUN, seed=FIT_SEEDS[dataset], steps=STEPS,
                evaluation_seed=SEEDS[dataset], positive_spectral_gain=True, new_priors=2,
                action_power_normalized=True, fixed_front_end=True)


def source_smoke(model, source, sample, reference, teacher, dataset, *, atol):
    context, action = model.observe(sample)
    with torch.no_grad():
        expected = (source.original.packet(sample)[0] if dataset == 'lora'
                    else source.original.physical(sample)[0])
        for value in core.restore(model, sample, dataset, readout=True):
            torch.testing.assert_close(value, expected, rtol=0., atol=atol)
        opened = context._replace(strength=torch.ones_like(context.strength))
    first, final, _ = model.refine(opened, action)
    scores = teacher(torch.cat((first, final))).unflatten(0, (2, len(sample)))
    loss = -(reference.softmax(-1) * scores.log_softmax(-1)).sum(-1).mean()
    endpoints = [p.temporal.out.bias for p in model.priors] + [p.spectral.gain[-1].bias for p in model.priors]
    for gradient in torch.autograd.grad(loss, endpoints):
        if not bool(gradient.isfinite().all() & (gradient.abs().sum() > 0.)):
            raise ValueError('Both time priors and positive spectral gains need finite real-source gradients')
    print('RELATIVE_MAP_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)


def summary_for_profile(packets, dataset):
    count = COUNTS[dataset]
    views = VIEWS[dataset]
    if packets.shape != (count * len(views), 2, len(PROFILE_FIELDS)) or not np.isfinite(packets).all():
        raise ValueError('Physics measurements must match all frozen native views')
    return {view: [{field: q.tolist() for field, q in zip(PROFILE_FIELDS, stage, strict=True)} for stage in
                   np.quantile(rows, (.10, .50, .90), axis=0).transpose(1, 2, 0)]
            for view, rows in zip(views, np.split(packets, len(views)), strict=True)}


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the declared physical CUDA binding')
    numerical_policy()
    torch.manual_seed(FIT_SEEDS[dataset])
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root'])/dataset
    original, source, allowed, inherited, teacher = swap.budget.BASE.bind_source(rt)
    proof, weights = swap.budget.formal.fit_state(rt)
    device = swap.budget.BASE.DEVICE
    trusted = parent.TrustedStageRecovery(inherited, proof['source_anchor']).to(device).eval()
    with torch.no_grad():
        for key in parent.TRUST_BUFFERS:
            getattr(trusted, key).copy_(weights[key])
    del weights, inherited
    model = RelativeMapRecovery(trusted).to(device).eval()
    _, group_names = parent.source_coverage.source_domains(rt, source)
    budget = core.SourceBudget(FIT_SEEDS[dataset], STEPS, BATCH[dataset], coverage.PER_SESSION[dataset], HOLDOUT, LR)
    core.fit(rt, root, model, trusted, teacher, allowed, budget=budget, source_objective=phase_objective,
             extra_loss=difficult_pair_loss, fit_contract=fit_identity, source_group_names=group_names,
             cache_on_cpu=dataset == 'lora', smoke_atol=3.e-6, smoke_check=source_smoke)
    batches = []

    def readouts(model, context, action):
        stages, stats = model.refine(context, action, profile=True)
        batches.append(np.from_dlpack(stats.cpu()).copy())
        return (*stages, model.refine(context, action, real_gain=False)[1],
                model.refine(context, action, relative_scale=False)[1])

    core.predict(rt, root, model, original, source, teacher, allowed, panel_builder=panel, counts=COUNTS,
                 arm_names=ARMS, views=VIEWS, target_loader=parent.target_batches, arm_readouts=readouts)
    metrics = np.concatenate(batches)
    summary = summary_for_profile(metrics, dataset)
    with (root/'mechanism-arrays.npz').open('xb') as stream:
        np.savez_compressed(stream, metrics=metrics)
    write(root/'mechanism.json', dict(fields=PROFILE_FIELDS, quantile_order=[.10,.50,.90], views=summary))


def frozen(root, dataset):
    fixed, arms = core.frozen(root, dataset, run_id=RUN, counts=COUNTS, arm_names=ARMS, seeds=SEEDS,
                             fit_contract=fit_identity, excluded_panels=EXCLUSIONS, receivers=RX, views=VIEWS)
    summary = read(root/'mechanism.json')
    if set(summary['views']) != set(VIEWS[dataset]) or summary['fields'] != list(PROFILE_FIELDS):
        raise ValueError('Complete physics diagnostics must precede the official truth join')
    if dataset == 'lora' and fixed.get('replayed_panel') != parent.RUN:
        raise ValueError('Expected the fixed previously scored LoRa panel')
    return fixed, arms


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    def summary(dataset, predictions, labels, *, receiver, seed):
        result = parent.summarize(dataset, predictions, labels, receiver=receiver, seed=seed)
        result.update(run_id=RUN)
        return result

    side = args.dataset
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU truth-last scoring requires a new output')
    fixed, arms = frozen(args.screen, side)
    frozen(args.other_screen, 'lora' if side == 'wisig' else 'wisig')
    candidate = arms.pop('candidate')
    if side == 'lora':
        verdict = scoring.score_lora(args, fixed, candidate, additional=arms, summarize=summary, views=VIEWS[side])
    else:
        verdict = scoring.score_wisig(args, fixed, candidate, additional=arms, summarize=summary,
                                     verify_receiver=True, views=VIEWS[side])
    write(args.output, verdict)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    target = releases/'20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    base = swap.budget.BASE
    dependencies = [runs/REFERENCE, target, releases/(base.FORMAL_PARENT+'-release'), runs/parent.RUN/'lora']
    dependencies.extend(runs/item.RUN/'wisig' for item in HISTORY)
    for side in swap.DATASETS:
        dependencies.extend((runs/swap.budget.short.RUNS[side], runs/base.PARENT/side,
                             runs/base.CACHE/side, runs/coverage.RUNS[side]))
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(args.repo), run_root=str(runs/RUN),
              release_root=str(releases/(RUN+'-release')), native_target_root=str(target),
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
    pub = sub.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name, type=Path, required=True)
    sc = sub.add_parser('score')
    sc.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for name in ('screen','other-screen','output','project','dataset-root','control-root','historical-root'):
        sc.add_argument('--'+name, type=Path, required=name in ('screen','other-screen','output'))
    args = parser.parse_args()
    if args.action == 'score':
        score(args)
    elif args.action == 'publish':
        publish(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong action-normalized runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
