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


def select_panel(rt, dataset, *, run_id, seed, history, exclusions):
    runs = Path(rt['project'])/'runs'
    count = COUNTS[dataset]
    fixed = dict(run_id=run_id, dataset=dataset, receiver=RX[dataset], count=count, seed=seed,
                 status='FIXED_BEFORE_PREDICTION', historic_exposure=True, excluded_panels=exclusions[dataset])
    if dataset == 'lora':
        saved, _ = parent.frozen(runs/parent.RUN/dataset, dataset)
        return dict(fixed, blind_order_indices=saved['blind_order_indices'], replayed_panel=parent.RUN)

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    ids = np.load(runs/REFERENCE/'physical_ids.npy', allow_pickle=False)
    used = []
    for item in history:
        saved, _ = item.frozen(runs/item.RUN/dataset, dataset)
        rows = saved['reference_indices']
        if ids[rows].tolist() != saved['physical_ids']:
            raise ValueError('Historical WiSig panel does not match the frozen opaque IDs')
        used.extend(rows)
    pool = receiver_indices(ids, swap.WISIG_RX_INDEX)
    remaining = np.setdiff1d(pool, used)
    if len(pool) != 24000 or len(remaining) != 24000 - len(history) * count:
        raise ValueError('Expected distinct historical panels from the fixed 14-7 pool')
    rows = np.random.default_rng(seed).choice(remaining, count, replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(),
                receiver_index=swap.WISIG_RX_INDEX)


def panel(rt, dataset):
    return select_panel(rt, dataset, run_id=RUN, seed=SEEDS[dataset], history=HISTORY, exclusions=EXCLUSIONS)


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
    endpoints = [p.temporal.out.weight for p in model.priors] + [p.spectral.gain[-1].weight for p in model.priors]
    for gradient in torch.autograd.grad(loss, endpoints):
        if not bool(gradient.isfinite().all() & (gradient.abs().sum() > 0.)):
            raise ValueError('Both time priors and positive spectral gains need finite real-source gradients')
    print('RELATIVE_MAP_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)


def summary_for_profile(packets, dataset, fields):
    count = COUNTS[dataset]
    views = VIEWS[dataset]
    if packets.shape != (count * len(views), 2, len(fields)) or not np.isfinite(packets).all():
        raise ValueError('Physics measurements must match all frozen native views')
    return {view: [{field: q.tolist() for field, q in zip(fields, stage, strict=True)} for stage in
                   np.quantile(rows, (.10, .50, .90), axis=0).transpose(1, 2, 0)]
            for view, rows in zip(views, np.split(packets, len(views)), strict=True)}


def run_candidate(rt, dataset, gpu, *, model_type, budget, fit_contract, smoke_check, arm_names,
                  build_panel, profile_fields, ablations, additional_state=None,
                  extra_loss=difficult_pair_loss, bind_readout=None, source_pair_loader=None):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the declared physical CUDA binding')
    numerical_policy()
    torch.manual_seed(budget.seed)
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
    model = model_type(trusted).to(device).eval()
    _, group_names = parent.source_coverage.source_domains(rt, source)
    clean_readout = None if bind_readout is None else bind_readout(rt)
    if clean_readout is not None:
        with torch.no_grad():
            sample = original.joint.source_io.packet_arrays(source, allowed[:2], dataset)
            received = original.joint.as_complex(np.array(sample, copy=True))
            protected = clean_readout(received, received.real.new_zeros((len(received), 1)), received)
            if protected.shape != received.shape or not bool(protected.isfinite().all()):
                raise ValueError('The protected real source readout changed the native IQ interface')
        print('CLEAN_READOUT_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)
    extra = None if additional_state is None else (root/f'{additional_state}.pt', getattr(model, additional_state))
    core.fit(rt, root, model, trusted, teacher, allowed, budget=budget, source_objective=phase_objective,
             extra_loss=extra_loss, fit_contract=fit_contract, source_group_names=group_names,
             cache_on_cpu=dataset == 'lora', smoke_atol=3.e-6, smoke_check=smoke_check, extra_checkpoint=extra,
             source_pair_loader=source_pair_loader)
    if extra is not None:
        checkpoint, module = extra
        module.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    batches = []

    def readouts(model, context, action):
        stages, stats = model.refine(context, action, profile=True)
        batches.append(np.from_dlpack(stats.cpu()).copy())
        return (*stages, *(model.refine(context, action, **switches)[1] for switches in ablations))

    core.predict(rt, root, model, original, source, teacher, allowed, panel_builder=build_panel, counts=COUNTS,
                 arm_names=arm_names, views=VIEWS, target_loader=parent.target_batches, arm_readouts=readouts,
                 clean_readout=clean_readout)
    metrics = np.concatenate(batches)
    summary = summary_for_profile(metrics, dataset, profile_fields)
    with (root/'mechanism-arrays.npz').open('xb') as stream:
        np.savez_compressed(stream, metrics=metrics)
    write(root/'mechanism.json', dict(fields=profile_fields, quantile_order=[.10,.50,.90], views=summary))


def worker(rt, dataset, gpu):
    budget = core.SourceBudget(FIT_SEEDS[dataset], STEPS, BATCH[dataset], coverage.PER_SESSION[dataset], HOLDOUT, LR)
    run_candidate(rt, dataset, gpu, model_type=RelativeMapRecovery, budget=budget, fit_contract=fit_identity,
                  smoke_check=source_smoke, arm_names=ARMS, build_panel=panel, profile_fields=PROFILE_FIELDS,
                  ablations=({'real_gain': False}, {'relative_scale': False}))


def frozen_profile(root, dataset, *, run_id, arms, seeds, fit_contract, exclusions, profile_fields):
    fixed, arms = core.frozen(root, dataset, run_id=run_id, counts=COUNTS, arm_names=arms, seeds=seeds,
                             fit_contract=fit_contract, excluded_panels=exclusions, receivers=RX, views=VIEWS)
    summary = read(root/'mechanism.json')
    if set(summary['views']) != set(VIEWS[dataset]) or summary['fields'] != list(profile_fields):
        raise ValueError('Complete physics diagnostics must precede the official truth join')
    if dataset == 'lora' and fixed.get('replayed_panel') != parent.RUN:
        raise ValueError('Expected the fixed previously scored LoRa panel')
    return fixed, arms


def frozen(root, dataset):
    return frozen_profile(root, dataset, run_id=RUN, arms=ARMS, seeds=SEEDS, fit_contract=fit_identity,
                          exclusions=EXCLUSIONS, profile_fields=PROFILE_FIELDS)


def score_profile(args, *, validate, run_id):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    def summary(dataset, predictions, labels, *, receiver, seed):
        result = parent.summarize(dataset, predictions, labels, receiver=receiver, seed=seed)
        result.update(run_id=run_id)
        return result

    side = args.dataset
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU truth-last scoring requires a new output')
    fixed, arms = validate(args.screen, side)
    validate(args.other_screen, 'lora' if side == 'wisig' else 'wisig')
    candidate = arms.pop('candidate')
    if side == 'lora':
        verdict = scoring.score_lora(args, fixed, candidate, additional=arms, summarize=summary, views=VIEWS[side])
    else:
        verdict = scoring.score_wisig(args, fixed, candidate, additional=arms, summarize=summary,
                                     verify_receiver=True, views=VIEWS[side])
    write(args.output, verdict)


def score(args):
    score_profile(args, validate=frozen, run_id=RUN)


def publish_profile(args, *, run_id, runner, history, extra_dependencies=()):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    target = releases/'20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    base = swap.budget.BASE
    dependencies = [runs/REFERENCE, target, releases/(base.FORMAL_PARENT+'-release'), runs/parent.RUN/'lora']
    dependencies.extend(runs/item.RUN/'wisig' for item in history)
    dependencies.extend(project/path for path in extra_dependencies)
    for side in swap.DATASETS:
        dependencies.extend((runs/swap.budget.short.RUNS[side], runs/base.PARENT/side,
                             runs/base.CACHE/side, runs/coverage.RUNS[side]))
    rt.update(run_id=run_id, runner=runner, code_commit=release_commit(args.repo), run_root=str(runs/run_id),
              release_root=str(releases/(run_id+'-release')), native_target_root=str(target),
              external_releases=list(map(str, dependencies)))
    release(args.repo, args.output, rt, args.ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def publish(args):
    publish_profile(args, run_id=RUN, runner=MODULE, history=HISTORY)


def native_main(description, *, run_id, runner, validate, predict, publish, score):
    parser = argparse.ArgumentParser(description=description)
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
        if (rt.get('run_id'), rt.get('runner')) != (run_id, runner):
            raise ValueError('Wrong native recovery runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=validate, reuse_lora=False)
        else:
            predict(rt, args.dataset, args.gpu)


def main():
    native_main(__doc__, run_id=RUN, runner=MODULE, validate=frozen, predict=worker, publish=publish, score=score)


if __name__ == '__main__':
    main()
