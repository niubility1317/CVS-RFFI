"""Fit local phase-relative DURA/real-gain refinement on legal source IQ."""

import argparse
import os
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_waveform_trajectory_run as previous
from experiments.pamf_lora_main.dura_real_gain_local_phase import LocalPhaseStages, aligned_source_error
from experiments.pamf_lora_main.dura_real_gain_observation_increment import ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_source_dual_stage import difficult_pair_loss
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-local-phase-s2026122711-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_local_phase_run'
core, swap, joint, coverage = previous.core, previous.swap, previous.joint, previous.coverage
RX, VIEWS = previous.RX, previous.VIEWS
COUNTS = dict(lora=800, wisig=1200)
SEEDS = dict(lora=2026122711, wisig=2026122719)
FIT_SEEDS = previous.previous.SEEDS
WISIG_HISTORY = (*previous.WISIG_HISTORY, previous)
EXCLUSIONS = dict(lora=[previous.RUN], wisig=[entry.RUN for entry in WISIG_HISTORY])
ARMS = ('first', 'candidate', 'increment_parent', 'phase_projection_disabled', 'spectral_disabled')
STEPS, LR, BATCH = previous.STEPS, previous.LR, previous.BATCH


def panel(rt, dataset):
    rng = np.random.default_rng(SEEDS[dataset])
    runs = Path(rt['project']) / 'runs'
    fixed = dict(run_id=RUN, dataset=dataset, receiver=RX[dataset], count=COUNTS[dataset],
                 seed=SEEDS[dataset], status='FIXED_BEFORE_PREDICTION', historic_exposure=True,
                 excluded_panels=EXCLUSIONS[dataset])
    if dataset == 'lora':
        prior, _ = previous.frozen(runs / previous.RUN / dataset, dataset)
        available = np.setdiff1d(np.arange(2000), prior['blind_order_indices'])
        if len(available) != 1200:
            raise ValueError('Expected the fixed complement of the first B210-2 panel')
        return dict(fixed, blind_order_indices=rng.choice(available, COUNTS[dataset], replace=False).tolist())

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    used = []
    for entry in WISIG_HISTORY:
        old, _ = entry.frozen(runs / entry.RUN / dataset, dataset)
        rows = old['reference_indices']
        if ids[rows].tolist() != old['physical_ids']:
            raise ValueError('Earlier WiSig physical rows differ from the current archive')
        used.extend(rows)
    available = np.setdiff1d(receiver_indices(ids, swap.WISIG_RX_INDEX), used)
    if len(available) != 13200:
        raise ValueError('Expected the complement of nine WiSig source-independent target panels')
    rows = rng.choice(available, COUNTS[dataset], replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(),
                receiver_index=swap.WISIG_RX_INDEX)


def fit_identity(dataset):
    return dict(core.fit_identity(dataset), run_id=RUN, seed=FIT_SEEDS[dataset], steps=STEPS,
                evaluation_seed=SEEDS[dataset], phase_anchor=core.RUN, phase_anchor_commit=joint.retention.PARENT_COMMIT,
                local_phase_tiles=8, both_new_priors=True)


def source_smoke(model, source, sample, reference, teacher, dataset, *, atol):
    with torch.no_grad():
        context, action = model.observe(sample)
        for candidate in core.restore(model, sample, dataset, readout=True):
            torch.testing.assert_close(candidate, context.anchor, atol=atol, rtol=0.)
    first, final, _ = model.refine(context, action)
    predictions = teacher(torch.cat((first, final))).unflatten(0, (2, len(sample)))
    soft = reference.softmax(-1)
    loss = -(soft * predictions.log_softmax(-1)).sum(-1).mean()
    outputs = [p.temporal.out.bias for p in model.priors]
    for grad in torch.autograd.grad(loss, outputs):
        if not bool(grad.isfinite().all() & (grad.abs().sum() > 0.)):
            raise ValueError('The new local phase priors must receive finite real-source gradients')
    print('LOCAL_PHASE_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)


def objective(recovered, logits, reference, baseline, clean, anchor, class_balance):
    error = aligned_source_error(recovered, clean, anchor)
    return core.training_loss(recovered, logits, reference, baseline, clean, anchor, class_balance, paired_error=error)


def comparison(model, context, action):
    stages = model.refine(context, action)
    no_phase = model.refine(context, action, preserve_phase=False)[1]
    no_spectral = model.refine(context, action, spectral=False)[1]
    return (*stages, no_phase, no_spectral)


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected one registered physical device')
    numerical_policy()
    torch.manual_seed(FIT_SEEDS[dataset])
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    original, source, allowed, inherited, teacher = swap.budget.BASE.bind_source(rt)
    proof, state = swap.budget.formal.fit_state(rt)
    device = swap.budget.BASE.DEVICE
    short = TrustedStageRecovery(inherited, proof['source_anchor']).to(device).eval()
    short.load_state_dict(state, strict=True)
    short.requires_grad_(False)
    parent = ObservationIncrement(short).to(device).eval().requires_grad_(False)
    parent.priors.load_state_dict(joint.retention.load_parent(rt, dataset), strict=True)
    model = LocalPhaseStages(short, parent).to(device).eval()
    del inherited, state
    budget = core.SourceBudget(FIT_SEEDS[dataset], STEPS, BATCH[dataset], coverage.PER_SESSION[dataset],
                              previous.previous.RESERVE, LR)
    core.fit(rt, root, model, short, teacher, allowed, budget=budget, source_objective=objective, smoke_check=source_smoke,
             extra_loss=difficult_pair_loss, fit_contract=fit_identity, cache_on_cpu=dataset == 'lora', smoke_atol=3e-6)
    core.predict(rt, root, model, original, source, teacher, allowed, panel_builder=panel, counts=COUNTS,
                 arm_names=ARMS, views=VIEWS, target_loader=previous.target_batches, arm_readouts=comparison)


def frozen(root, dataset):
    return core.frozen(root, dataset, run_id=RUN, counts=COUNTS, arm_names=ARMS, seeds=SEEDS,
                       fit_contract=fit_identity, excluded_panels=EXCLUSIONS, receivers=RX, views=VIEWS)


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
    dependencies = [releases / (core.RUN + '-release'), runs / REFERENCE, target, runs / previous.RUN / 'lora',
                    releases / (swap.budget.BASE.FORMAL_PARENT + '-release')]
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
            raise ValueError('Wrong local-phase runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
