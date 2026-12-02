"""Freeze and score the four-coordinate R07 action on real Practical panels."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_prior_time_grid_run as paired
from experiments.pamf_lora_main import dura_real_gain_spectral_consensus_run as recent
from experiments.pamf_lora_main.dura_real_gain_phase_action import (
    END, START, PhaseActionRecovery, phase_averaged_action, trust_amount,
)


RUNS = {'lora': '20261203-phase1-lora-phase-action-s2026120411-r01',
        'wisig': '20261203-phase1-wisig-phase-action-s2026120419-r01'}
SEEDS = {'lora': 2026120411, 'wisig': 2026120419}
POLICY = dict(paired.POLICY, seeds=SEEDS, receivers={'lora': 'b210_2', 'wisig': 'index-2'})
HISTORY = (*recent.HISTORY, recent.RUN)
GPUS = {'lora': (0, 7), 'wisig': (1, 3)}
DESIGN = dict(rotation_degrees=[0, 90, 180, 270],
              mixture='uniform_phase_transport_in_real_linear_R07',
              clean_transition=[START, END], unchanged_echo_coefficients=True,
              unchanged_R02_R17_and_variance=True)


class LoRaPhaseAction(PhaseActionRecovery, paired.recent.echo.EchoRecalibratedRecovery):
    pass


class WiSigPhaseAction(PhaseActionRecovery, paired.echo_identity.EchoIdentityRecovery):
    pass


MODELS = {'lora': LoRaPhaseAction, 'wisig': WiSigPhaseAction}


def panel(rt):
    dataset = rt['dataset']
    count, seed = POLICY['counts'][dataset], SEEDS[dataset]
    if dataset == 'wisig':
        return paired.panels.panel(rt, excluded_panels=HISTORY, excluded_count=6800, count=count, seed=seed)
    selected = np.random.default_rng(seed).choice(2000, count, replace=False)
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=POLICY['receivers'][dataset],
                count=count, seed=seed, historic_exposure=True, blind_order_indices=selected.tolist())


@torch.no_grad()
def source_diagnostic(rt, ids, candidate):
    from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage_run as coverage
    from experiments.pamf_lora_main.dura_real_gain_unified_fingerprint import checked_pair_cache

    dataset = rt['dataset']
    group_count, per_group = coverage.SESSION_COUNTS[dataset], coverage.PER_SESSION[dataset]
    contract = dict(source_U=group_count * per_group, source_sessions=group_count, source_per_session=per_group)
    cache, (clean, left, right), _, _ = checked_pair_cache(rt, ids, contract, memory_map=True)
    rows_per_session = 8
    rng = np.random.default_rng(SEEDS[dataset] + 50)
    sample = torch.tensor([g * per_group + offset for g in range(group_count)
                           for offset in rng.choice(per_group, rows_per_session, replace=False).tolist()],
                          dtype=torch.long)
    target = clean.index_select(0, sample).to(paired.base.DEVICE)
    results = {}
    batch = 8 if dataset == 'lora' else 64
    for name, wave in zip(('clean', 'left', 'right'), (clean, left, right), strict=True):
        selected = wave.index_select(0, sample).to(paired.base.DEVICE)
        raw_errors, new_errors, doses = [], [], []
        for received, expected in zip(selected.split(batch), target.split(batch), strict=True):
            local, scale, observed, coarse, base, sigma = candidate.observation(received)
            trust = candidate.observation_trust(observed, coarse, local / scale, base, sigma)
            amount = trust_amount(trust)
            averaged = phase_averaged_action(candidate.original.physical, observed, coarse, base, amount)
            denominator = observed.abs().square().mean(-1).clamp_min(1e-8)
            raw_errors.append((observed - base(expected / scale)).abs().square().mean(-1) / denominator)
            new_errors.append((observed - averaged(expected / scale)).abs().square().mean(-1) / denominator)
            doses.append(amount.reshape(-1))
        before, after, strength = (torch.cat(x).reshape(group_count, rows_per_session)
                                   for x in (raw_errors, new_errors, doses))
        if not bool((before.isfinite() & after.isfinite() & strength.isfinite()).all()):
            raise FloatingPointError('Invalid source R07 projection')
        results[name] = dict(mean_before=float(before.mean()), mean_after=float(after.mean()),
                             improved=int((after < before).sum()), hurt=int((after > before).sum()),
                             median_dose=float(strength.median()), by_session={
                                 str(key): [float(a.mean()), float(b.mean())]
                                 for key, a, b in zip(cache['source_groups'], before, after, strict=True)})
    write(Path(rt['run_root']) / 'source-forward-check.json',
          dict(dataset=dataset, source=True, target_reads=0, source_tx_reads=0, fitted_updates=0,
               rows=len(sample), rows_per_session=rows_per_session, results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for stage in ('dispatch', 'predict'):
        stages.add_parser(stage).add_argument('runtime', type=Path)
    publish = stages.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, required=True, type=Path)
    truth = stages.add_parser('score')
    for name in ('screen', 'other-screen', 'output', 'project', 'control-root', 'historical-root', 'dataset-root'):
        truth.add_argument('--' + name, required=name in ('screen', 'other-screen', 'output'), type=Path)
    for command in (publish, truth):
        command.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.stage == 'score':
        # Verify independent terminal records as well as exact frozen packet arrays.
        for root in (args.screen, args.other_screen):
            if read(root / 'state.json')['status'] != 'PREDICTIONS_FROZEN':
                raise ValueError('Both registered predictions must freeze before scoring')
        paired.score(args, policy=POLICY, parent_name='frozen_parent')
        return
    if args.stage == 'publish':
        from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage_run import RUNS as cache

        dataset = args.dataset
        parent, source = paired.PARENTS[dataset], cache[dataset]
        dependencies = (f'{parent}/fit.json', f'{parent}/model.pt',
                        f'{source}/fit.json', f'{source}/legal-source-pairs.pt')
        paired.base.publish(args.repo, args.output, args.context, args.ssh_config, dataset,
                            runner=__spec__.name, runs_by_dataset=RUNS,
                            panel_history=HISTORY if dataset == 'wisig' else (),
                            additional_sources=dependencies)
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected four-coordinate R07 experiment')
    if args.stage == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[dataset], stages=('predict',))
    else:
        paired.predict(rt, candidate_types=MODELS, design=DESIGN, policy=POLICY, source_diagnostic=source_diagnostic)


if __name__ == '__main__':
    main()
