"""Fit and test the shared stage conditioner on clean and Practical low urban."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_practical_fusion_run as previous
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_fingerprint as fingerprint
from experiments.pamf_lora_main import dura_real_gain_unified_fingerprint_run as registered
from experiments.pamf_lora_main import dura_real_gain_unified_paired_prior as paired
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as source
from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import (
    ANCHOR_EDIT_LIMIT,
    BANDS,
    ROUTING,
    StageConditionedRecovery,
)


RUNS = {'lora': '20261202-phase1-lora-stage-condition-s2026120461-r01',
        'wisig': '20261202-phase1-wisig-stage-condition-s2026120469-r01'}
SEEDS = {'lora': 2026120461, 'wisig': 2026120469}
STEPS = {'lora': 960, 'wisig': 900}
RECEIVERS = previous.RECEIVERS
COUNTS = previous.COUNTS
PANEL_SEEDS = {'lora': previous.SCREEN_SEEDS['lora'], 'wisig': SEEDS['wisig']}
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=PANEL_SEEDS)
GPUS = {'lora': 5, 'wisig': 3}


def history(dataset):
    if dataset == 'lora':
        return (previous.RUNS[dataset],)
    return (*previous.history(dataset), previous.RUNS[dataset])


def panel(rt, *, seeds=PANEL_SEEDS, panels=history, wisig_prior_count=2600):
    dataset = rt['dataset']
    runs = Path(rt['project']) / 'runs'
    receiver, count, seed = RECEIVERS[dataset], COUNTS[dataset], seeds[dataset]
    status = 'FIXED_BEFORE_PREDICTION'
    if dataset == 'lora':
        old = read(runs / panels(dataset)[0] / 'panel.json')
        if (old['status'], old['receiver'], old['count'], old['seed']) != (status, receiver, count, seed):
            raise ValueError('Expected the registered LoRa Practical comparison panel')
        return old

    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    previous_panels = [read(runs / name / 'panel.json') for name in panels(dataset)]
    excluded = {key for old in previous_panels for key in old['physical_ids']}
    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    rows = receiver_indices(ids, registered.WISIG_RX_INDEX)
    eligible = rows[~np.isin(ids[rows], tuple(excluded))]
    if (any(old['receiver'] != receiver or old['status'] != status for old in previous_panels)
            or len(excluded) != wisig_prior_count or len(eligible) != 24000 - wisig_prior_count):
        raise ValueError('Expected the unused complement of the registered WiSig panels')
    chosen = np.random.default_rng(seed).choice(eligible, count, replace=False)
    return dict(status=status, dataset=dataset, receiver=receiver, count=count, seed=seed,
                historic_exposure=True, physical_ids=ids[chosen].tolist(), reference_indices=chosen.tolist(),
                excluded_panels=list(panels(dataset)))


def expected(dataset):
    coverage = registered.coverage
    return dict(paired.expected(dataset), method='unified_stage_conditioned_real_gain',
                seed=SEEDS[dataset], steps=STEPS[dataset], routing=ROUTING,
                trainable=['shared_stage_real_gain_conditioner'], R17_priors_frozen=True,
                stage_bands=BANDS, lora_relative_edit_limit=ANCHOR_EDIT_LIMIT,
                source_anchor=registered.projected.ANCHORS[dataset],
                source_anchor_ranking=paired.RUNS[dataset], source_pairs_run=coverage.RUNS[dataset],
                source_sessions=coverage.SESSION_COUNTS[dataset], source_per_session=coverage.PER_SESSION[dataset],
                source_U=coverage.SESSION_COUNTS[dataset] * coverage.PER_SESSION[dataset],
                training_families=['practical'], clean_raw_logit_kl_weight=3., clean_raw_soft_margin_weight=.5)


def training_setup(original, *, anchor):
    model = StageConditionedRecovery(original, anchor).to(base.DEVICE).eval()
    return model, ((model.conditioner, 8e-4),)


@torch.no_grad()
def check_initial(model, received, *, dataset):
    _, local, posterior, _ = base.native_parts(model.original, received, dataset)
    patched, _, _, control = base.native_parts(model, received, dataset, routing=ROUTING)
    reference = local if model.anchor == 'real_gain' else posterior
    torch.testing.assert_close(patched, reference, rtol=0, atol=0)
    torch.testing.assert_close(control, torch.zeros_like(control), rtol=0, atol=0)


def branch_pair(model, received):
    output, local, _, _ = model.recover(received)
    return (output, local) if model.anchor == 'real_gain' else (local, output)


def objective(waves, scores, clean_logits, old_iq, old_logits, *, index):
    selected = slice(index, index + 1)
    candidate = scores[:, index]
    return (paired.loss_on_views(waves[:, selected], scores[:, selected], clean_logits,
                                 old_iq[selected], old_logits[:, selected])
            + .35 * source.soft_order_margin(candidate[:2], clean_logits).amax(0).mean()
            + 3. * base.risk(clean_logits, candidate[2]).mean()
            + .5 * source.soft_order_margin(candidate[2], clean_logits).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    publish = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, type=Path, required=True)
    publish.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = PurePosixPath(registered.coverage.RUNS[dataset])
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=history(dataset),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected stage-conditioned Practical run')
    anchor = registered.projected.ANCHORS[dataset]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[dataset])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(StageConditionedRecovery, anchor=anchor), routing=ROUTING)
    else:
        paired.fit(rt, smoke=args.action == 'smoke', fit_contract=expected,
                   training_setup=partial(training_setup, anchor=anchor), branch_pair=branch_pair,
                   objective=partial(objective, index=0 if anchor == 'real_gain' else 1),
                   check_initial=partial(check_initial, dataset=dataset),
                   prepare_source=fingerprint.prepare_cache, batch_sizes=registered.coverage.BATCH)


if __name__ == '__main__':
    main()
