"""Refit the dual-prior R17 on legal source pairs and blind-score its active prior."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_coarse_projection_run as paired_panel
from experiments.pamf_lora_main import dura_real_gain_source_session_risk_run as source
from experiments.pamf_lora_main.dura_real_gain_directional_prior import (
    DirectionalPriorRecovery,
    without_directional_prior,
)


base_run, base = source.base_run, source.base
RUNS = {'lora': '20261202-phase1-lora-r17-directional-prior-s2026120681-r01',
        'wisig': '20261202-phase1-wisig-r17-directional-prior-s2026120689-r01'}
POLICY, COUNTS, RECEIVERS = paired_panel.POLICY, paired_panel.COUNTS, paired_panel.RECEIVERS
GPUS, MINIMUM_FREE_MIB, BATCH = paired_panel.GPUS, paired_panel.MINIMUM_FREE_MIB, paired_panel.BATCH
EXTRAS = (('refit_local', 'refit_local_'), ('prior_disabled', 'prior_disabled_'))


def panel(rt):
    dataset = rt['dataset']
    value = read(Path(rt['project']) / 'runs' / paired_panel.RUNS[dataset] / 'panel.json')
    if (value['status'], value['dataset'], value['receiver'], value['count'], value['seed']) != (
            'FIXED_BEFORE_PREDICTION', dataset, RECEIVERS[dataset], COUNTS[dataset], paired_panel.PANEL_SEEDS[dataset]):
        raise ValueError('Expected the identical preregistered paired panel')
    return value


def expected(dataset):
    return dict(source.expected(dataset), method='unified_r17_directional_real_gain_prior',
                steps=600, train_batch=BATCH[dataset],
                extra_prior='native_real_gain_radial_fft', extra_prior_max_relative_precision=1.,
                extra_prior_confidence='source_guard_times_r07_observation_consistency',
                stationary_target_includes_extra_precision=True, predict_same_checkpoint_prior_disabled=True)


def check_initial(model, received, *, dataset):
    _, local, posterior, _ = base.native_parts(model.original, received, dataset)
    reference = local if model.anchor == 'real_gain' else posterior
    torch.testing.assert_close(without_directional_prior(model, received), reference, rtol=0, atol=0)
    active, _, _, _ = base.native_parts(model, received, dataset, routing=base_run.stage.ROUTING)
    if not active.isfinite().all():
        raise FloatingPointError('Expected finite enabled prior with the verified native source packet')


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
        cache = PurePosixPath(base_run.stage.registered.coverage.RUNS[dataset])
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(paired_panel.RUNS[dataset],),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected Practical directional prior run')
    anchor = base_run.stage.registered.projected.ANCHORS[dataset]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[dataset],
                   minimum_free_mib=MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(DirectionalPriorRecovery, anchor=anchor), routing=base_run.stage.ROUTING,
                     diagnostic=(EXTRAS[1][1], without_directional_prior))
    else:
        smoke = args.action == 'smoke'
        base_run.trust.fit(rt, smoke=smoke, anchor=anchor, architecture=DirectionalPriorRecovery,
                           fit_contract=expected, smoke_check=check_initial, prior_learning_rate=base_run.PRIOR_LR,
                           training_endpoints=base_run.training_endpoints, batch_sizes=None if smoke else BATCH,
                           training_readout=source.objective.training_readout)


if __name__ == '__main__':
    main()
