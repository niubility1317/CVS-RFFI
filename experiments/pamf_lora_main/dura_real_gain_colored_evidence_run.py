"""Fit current-packet colored observation precision and a real-gain prior."""

import argparse
import os
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_local_phase_run as previous
from experiments.pamf_lora_main.dura_real_gain_colored_evidence import ColoredEvidenceRecovery, paired_likelihood
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.dura_real_gain_waveform_trajectory_run import target_batches
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-colored-evidence-s2026122741-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_colored_evidence_run'
core, swap, joint, coverage = previous.core, previous.swap, previous.joint, previous.coverage
RX = dict(lora='n210_2', wisig='14-7')
VIEWS, COUNTS = previous.VIEWS, previous.COUNTS
SEEDS = dict(lora=2026122741, wisig=2026122749)
FIT_SEEDS = previous.FIT_SEEDS
WISIG_HISTORY = (*previous.WISIG_HISTORY, previous)
EXCLUSIONS = dict(lora=[joint.PRIORITY_RX], wisig=[entry.RUN for entry in WISIG_HISTORY])
ARMS = ('gain_only', 'candidate', 'increment_parent', 'color_only')
STEPS, HOLDOUT, LR = 2000, 32, .0008
BATCH = previous.BATCH


def panel(rt, dataset):
    rng = np.random.default_rng(SEEDS[dataset])
    runs = Path(rt['project']) / 'runs'
    fixed = dict(run_id=RUN, dataset=dataset, receiver=RX[dataset], count=COUNTS[dataset],
                 seed=SEEDS[dataset], status='FIXED_BEFORE_PREDICTION', historic_exposure=True,
                 excluded_panels=EXCLUSIONS[dataset])
    if dataset == 'lora':
        earlier = runs / joint.PRIORITY_RX / 'lora'
        meta = read(earlier / 'predictions-frozen.json')
        if (meta.get('status'), meta.get('code_commit'), meta.get('truth_read')) != (
                'PRIORITY_RX_PREDICTIONS_FROZEN', joint.PRIORITY_COMMIT, False) or RX[dataset] not in meta['members']:
            raise ValueError('Expected the original frozen N210-2 screen')
        used = np.load(earlier / RX[dataset] / 'positions.npy', allow_pickle=False)
        available = np.setdiff1d(np.arange(2000), used)
        if used.shape != (480,) or len(available) != 1520:
            raise ValueError('Expected the legal complement of the first N210-2 screen')
        return dict(fixed, blind_order_indices=rng.choice(available, COUNTS[dataset], replace=False).tolist())

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    used = []
    for entry in WISIG_HISTORY:
        old, _ = entry.frozen(runs / entry.RUN / dataset, dataset)
        rows = old['reference_indices']
        if ids[rows].tolist() != old['physical_ids']:
            raise ValueError('Earlier WiSig held rows differ from the frozen reference order')
        used.extend(rows)
    available = np.setdiff1d(receiver_indices(ids, swap.WISIG_RX_INDEX), used)
    if len(available) != 12000:
        raise ValueError('Expected the physical complement of ten earlier WiSig screens')
    rows = rng.choice(available, COUNTS[dataset], replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(),
                receiver_index=swap.WISIG_RX_INDEX)


def fit_identity(dataset):
    return dict(core.fit_identity(dataset), run_id=RUN, seed=FIT_SEEDS[dataset], steps=STEPS,
                evaluation_seed=SEEDS[dataset], anchor=core.RUN, anchor_commit=joint.retention.PARENT_COMMIT,
                learned_colored_likelihood=True, fixed_parent=True)


def smoke(model, source, sample, reference, teacher, dataset, *, atol):
    with torch.no_grad():
        context, action = model.observe(sample)
        for wave in (*model.solutions(context, action, include_color_only=True),
                     core.restore(model, sample, dataset)):
            torch.testing.assert_close(wave, context.anchor, atol=atol, rtol=0.)
        _, _, ratio = model.coefficients(context, action)
        torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=0., rtol=0.)
    _, fitted, _ = model.refine(context, action)
    score = teacher(fitted).log_softmax(-1)
    loss = -(score * reference.softmax(-1)).sum(-1).mean()
    gradient, = torch.autograd.grad(loss, model.evidence[-1].weight)
    if not bool(gradient.isfinite().all() & (gradient.flatten(1).abs().sum(-1) > 0.).all()):
        raise ValueError('Both next-step real-gain and observation precision need finite real gradients')
    print('COLORED_EVIDENCE_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)


def readouts(model, context, action):
    return model.solutions(context, action, include_color_only=True)


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected one registered physical GPU')
    numerical_policy()
    torch.manual_seed(FIT_SEEDS[dataset])
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    original, source, allowed, inherited, teacher = swap.budget.BASE.bind_source(rt)
    proof, weights = swap.budget.formal.fit_state(rt)
    device = swap.budget.BASE.DEVICE
    short = TrustedStageRecovery(inherited, proof['source_anchor']).to(device).eval()
    short.load_state_dict(weights, strict=True)
    short.requires_grad_(False)
    model = ColoredEvidenceRecovery(short).to(device).eval()
    del weights, inherited
    initial = joint.retention.load_parent(rt, dataset)
    model.priors.load_state_dict(initial, strict=True)
    budget = core.SourceBudget(FIT_SEEDS[dataset], STEPS, BATCH[dataset], coverage.PER_SESSION[dataset], HOLDOUT, LR)
    head = root / 'evidence.pt'
    core.fit(rt, root, model, short, teacher, allowed, budget=budget, warm_start=initial, lock_priors=True,
             source_objective=previous.objective, observation_loss=paired_likelihood, extra_checkpoint=(head, model.evidence),
             smoke_check=smoke, fit_contract=fit_identity, cache_on_cpu=dataset == 'lora', smoke_atol=3e-6)
    model.evidence.load_state_dict(torch.load(head, map_location=device, weights_only=True), strict=True)
    core.predict(rt, root, model, original, source, teacher, allowed, panel_builder=panel, counts=COUNTS,
                 arm_names=ARMS, views=VIEWS, target_loader=target_batches, arm_readouts=readouts)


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
    dependencies = [releases / (core.RUN + '-release'), runs / REFERENCE, target,
                    releases / (swap.budget.BASE.FORMAL_PARENT + '-release'),
                    runs / joint.PRIORITY_RX / 'lora' / RX['lora'] / 'positions.npy']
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
            raise ValueError('Wrong colored-evidence runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
