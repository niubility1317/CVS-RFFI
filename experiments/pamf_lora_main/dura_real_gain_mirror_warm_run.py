"""Fit the mirror-frequency coarse reference and screen historical low-suburban failures."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_run as stationary
from experiments.pamf_lora_main import dura_real_gain_timing_refinement_run as panels
from experiments.pamf_lora_main.dura_real_gain_mirror_warm import (
    COARSE_WEIGHT,
    EDIT_LIMIT,
    MirrorWarmRecovery,
    training_endpoints,
    without_mirror_warm,
)


base = stationary.base
RUNS = {'lora': '20261202-phase1-lora-r17-mirror-warm-s2026120891-r01',
        'wisig': '20261202-phase1-wisig-r17-mirror-warm-s2026120899-r01'}
SEEDS = {'lora': 2026120891, 'wisig': 2026120899}
GPUS = {'lora': 0, 'wisig': 7}
MINIMUM_FREE_MIB = panels.MINIMUM_FREE_MIB
VIEWS = ('clean', 'practical_low_suburban')
POLICY = dict(panels.POLICY, views=VIEWS)
RECEIVERS, COUNTS = POLICY['receivers'], POLICY['counts']
BATCH = {'lora': 8, 'wisig': 30}
STEPS = 720
EXTRAS = (('refit_local', 'refit_local_'), ('without_mirror_warm', 'without_mirror_warm_'))


def expected(dataset):
    return dict(stationary.expected(dataset), method='unified_r17_mirror_frequency_coarse_reference',
                seed=SEEDS[dataset], steps=STEPS, train_batch=BATCH[dataset], warm_map='r65_scalar_residual_reuse',
                trainable=['shared_stage_real_gain_conditioner', 'R17_all_priors', 'mirror_spectral_gain_head'],
                coarse_relative_limit=EDIT_LIMIT, coarse_source_weight=COARSE_WEIGHT,
                same_checkpoint_coarse_ablation=True)


def spectral_group(model):
    return ((model.spectral_gain, 8e-4),)


@torch.no_grad()
def check_initial(model, received, *, dataset):
    _, local, posterior, _ = base.native_parts(model.original, received, dataset)
    reference = local if model.anchor == 'real_gain' else posterior
    torch.testing.assert_close(without_mirror_warm(model, received), reference, rtol=3e-4, atol=1e-5)
    restored, trace = model.recover(received, trace=True)
    initial, refined = trace[6]
    if not bool(restored[0].isfinite().all()):
        raise FloatingPointError('Nonfinite native IQ after mirror-pair initialization')
    error = (refined - initial).norm(dim=-1)
    if not bool((error <= EDIT_LIMIT * initial.norm(dim=-1) + 1e-5).all()):
        raise ValueError('The fused initializer must satisfy its registered packet bound')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(action).add_argument('runtime', type=Path)
    pub = sub.add_parser('publish')
    for arg in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+arg, type=Path, required=True)
    pub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        d = args.dataset
        cache = PurePosixPath(stationary.stage.registered.coverage.RUNS[d])
        base.publish(args.repo, args.output, args.context, args.ssh_config, d, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(panels.previous.WORST_RUNS[d],),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id'] != RUNS[d]:
        raise ValueError('Unexpected mirror-frequency run')
    anchor = stationary.stage.registered.projected.ANCHORS[d]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panels.panel, gpu_index=GPUS[d],
                   minimum_free_mib=MINIMUM_FREE_MIB[d])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS, views=VIEWS,
                     adapt=partial(MirrorWarmRecovery, anchor=anchor), routing=stationary.stage.ROUTING,
                     diagnostic=(EXTRAS[1][1], without_mirror_warm))
    else:
        smoke = args.action == 'smoke'
        stationary.trust.fit(rt, smoke=smoke, anchor=anchor, architecture=MirrorWarmRecovery,
                             fit_contract=expected, smoke_check=check_initial,
                             prior_learning_rate=stationary.PRIOR_LR, training_endpoints=training_endpoints,
                             extra_groups=spectral_group, batch_sizes=None if smoke else BATCH)


if __name__ == '__main__':
    main()
