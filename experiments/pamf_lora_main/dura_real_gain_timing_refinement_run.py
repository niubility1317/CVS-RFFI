"""Refit residual timing and screen it at the historical worst Practical receivers."""

import argparse
from functools import partial
import json
from pathlib import Path, PurePosixPath
from statistics import median
from time import monotonic

import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_robust_likelihood_run as previous
from experiments.pamf_lora_main import dura_real_gain_source_session_risk_run as session
from experiments.pamf_lora_main.dura_real_gain_timing_refinement import (
    CLEAN_WEIGHT,
    MAX_DELAY,
    TIMING_WEIGHT,
    TimingRefinementRecovery,
    training_endpoints,
    without_timing,
)


base_run, base = session.base_run, session.base
RUNS = {'lora': '20261202-phase1-lora-r17-timing-s2026120801-r01',
        'wisig': '20261202-phase1-wisig-r17-timing-s2026120809-r01'}
POLICY = previous.WORST_POLICY
RECEIVERS, COUNTS = POLICY['receivers'], POLICY['counts']
BATCH, GPUS, MINIMUM_FREE_MIB = previous.BATCH, previous.GPUS, previous.MINIMUM_FREE_MIB
EXTRAS = (('refit_local', 'refit_local_'), ('timing_disabled', 'timing_disabled_'))


def panel(rt):
    d = rt['dataset']
    value = read(Path(rt['project']) / 'runs' / previous.WORST_RUNS[d] / 'panel.json')
    required = dict(dataset=d, receiver=RECEIVERS[d], count=COUNTS[d], seed=POLICY['seeds'][d],
                    status='FIXED_BEFORE_PREDICTION', historic_exposure=True, diagnostic_only=True)
    if any(value.get(key) != target for key, target in required.items()):
        raise ValueError('Expected the frozen historical-worst receiver panel')
    return {key: field for key, field in value.items() if key != 'diagnostic_only'}


def expected(dataset):
    return dict(session.expected(dataset), method='unified_r17_residual_fractional_timing',
                steps=600, train_batch=BATCH[dataset], warm_map='r65_scalar_residual_reuse',
                timing_limit_samples=MAX_DELAY, timing_loss_weight=TIMING_WEIGHT, timing_clean_weight=CLEAN_WEIGHT,
                same_checkpoint_timing_ablation=True,
                trainable=['shared_stage_real_gain_conditioner', 'R17_all_priors', 'post_r17_fractional_timing'])


def timing_group(model):
    return ((model.delay_head, 8e-4),)


@torch.no_grad()
def check_initial(model, received, *, dataset):
    _, local, posterior, _ = base.native_parts(model.original, received, dataset)
    reference = local if model.anchor == 'real_gain' else posterior
    original = model.recover(received, enable_output_refinement=False, reuse_warm_residual=False)[0]
    torch.testing.assert_close(original, reference, rtol=0, atol=0)
    reused = without_timing(model, received)
    torch.testing.assert_close(reused, original, rtol=3e-4, atol=1e-5)
    active, _, _, _ = base.native_parts(model, received, dataset, routing=base_run.stage.ROUTING)
    torch.testing.assert_close(active, reused, rtol=0, atol=0)

    example = received[:1]
    calls = {
        'original_solve': lambda: model.recover(example, enable_output_refinement=False, reuse_warm_residual=False),
        'reused_solve': lambda: without_timing(model, example),
        'reused_plus_timing': lambda: model.recover(example),
    }
    samples = {name: [] for name in calls}
    for i in range(11):
        sequence = tuple(calls) if i % 2 == 0 else tuple(reversed(calls))
        for name in sequence:
            torch.cuda.synchronize()
            start = monotonic()
            calls[name]()
            torch.cuda.synchronize()
            if i >= 2:
                samples[name].append(1000 * (monotonic() - start))
    print('SOURCE_WARM_MAP_B1', json.dumps({k: median(v) for k, v in samples.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for stage in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(stage).add_argument('runtime', type=Path)
    publish = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, type=Path, required=True)
    publish.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        d = args.dataset
        cache = PurePosixPath(base_run.stage.registered.coverage.RUNS[d])
        base.publish(args.repo, args.output, args.context, args.ssh_config, d, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(previous.WORST_RUNS[d],),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id'] != RUNS[d]:
        raise ValueError('Unexpected R17 timing refinement run')
    anchor = base_run.stage.registered.projected.ANCHORS[d]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[d], minimum_free_mib=MINIMUM_FREE_MIB[d])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(TimingRefinementRecovery, anchor=anchor), routing=base_run.stage.ROUTING,
                     diagnostic=(EXTRAS[1][1], without_timing))
    else:
        smoke = args.action == 'smoke'
        base_run.trust.fit(rt, smoke=smoke, anchor=anchor, architecture=TimingRefinementRecovery,
                           fit_contract=expected, smoke_check=check_initial, prior_learning_rate=base_run.PRIOR_LR,
                           training_endpoints=training_endpoints, batch_sizes=None if smoke else BATCH,
                           training_readout=session.objective.training_readout, extra_groups=timing_group)


if __name__ == '__main__':
    main()
