"""Train the source-calibrated Practical stage conditioner and freeze paired predictions."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath
from time import monotonic

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_stage_conditioning_run as stage
from experiments.pamf_lora_main.dura_real_gain_stage_trust import (
    CALIBRATION_PERIOD,
    CLEAN_QUANTILE,
    TrustedStageRecovery,
)


RUNS = {'lora': '20261202-phase1-lora-stage-trust-s2026120501-r01',
        'wisig': '20261202-phase1-wisig-stage-trust-s2026120509-r01'}
SEEDS = {'lora': 2026120501, 'wisig': 2026120509}
GPUS = {'lora': 0, 'wisig': 7}
COUNTS, RECEIVERS, base = stage.COUNTS, stage.RECEIVERS, stage.base
PANEL_SEEDS = dict(stage.PANEL_SEEDS, wisig=SEEDS['wisig'])
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=PANEL_SEEDS)


def history(dataset):
    runs = (stage.RUNS[dataset],)
    return runs if dataset == 'lora' else (*stage.history(dataset), *runs)


def expected(dataset):
    return dict(stage.expected(dataset), method='unified_source_trusted_stage_real_gain',
                seed=SEEDS[dataset], source_guard='r07_residual_discriminant',
                source_guard_calibration_period=CALIBRATION_PERIOD, source_guard_clean_quantile=CLEAN_QUANTILE,
                source_reference='matched_strong_branch_only', teacher_training_endpoints=1)


def fit(rt, *, smoke, anchor, architecture=TrustedStageRecovery, fit_contract=expected,
        smoke_check=stage.check_initial, prior_learning_rate=None, training_endpoints=None,
        training_readout=None, extra_groups=None, batch_sizes=None, source_replacement=None, extra_loss_factory=None):
    dataset = rt['dataset']
    candidate = None
    extra_loss = None

    def prepare(rt, original, source, ids, model, teacher, *, batch, smoke, proof):
        nonlocal candidate, extra_loss
        replacement = None if source_replacement is None else partial(source_replacement, original, source, ids)
        clean, left, right, logits, probe, schedule = stage.fingerprint.prepare_cache(
            rt, original, source, ids, model, teacher, batch=batch, smoke=smoke, proof=proof,
            replacement_view=replacement)
        candidate = architecture(model, anchor).to(base.DEVICE).eval()
        started = monotonic()
        diagnostics = candidate.calibrate(clean, left, right,
                                          per_group=1 if smoke else proof['source_per_session'], smoke=smoke)
        proof.update(diagnostics, source_guard_seconds=monotonic() - started)
        print('SOURCE_OBSERVATION_CALIBRATION', dataset, diagnostics, flush=True)
        if extra_loss_factory is not None:
            extra_loss = extra_loss_factory(rt, ids, proof, smoke=smoke)
        return clean, left, right, logits, probe, schedule

    def setup(original):
        if candidate is None or candidate.original is not original:
            raise ValueError('Expected the legal source guard calibration before fitting')
        groups = ((candidate.conditioner, 8e-4),)
        if prior_learning_rate is not None:
            groups += ((original.physical.priors, prior_learning_rate),)
        if extra_groups is not None:
            groups += extra_groups(candidate)
        return candidate, groups

    def reference(model, waves):
        restore = model.packet if anchor == 'real_gain' else model.physical
        return (restore(waves)[0],)

    def trainable_endpoint(model, waves):
        return (model.recover(waves)[0],)

    def supplemented_endpoints(model, reader, *waves):
        restored, scores, cost = training_endpoints(model, reader, *waves)
        return restored, scores, cost + extra_loss(model)

    stage.paired.fit(rt, smoke=smoke, fit_contract=fit_contract, training_setup=setup, branch_pair=trainable_endpoint,
                     objective=partial(stage.objective, index=0),
                     check_initial=partial(smoke_check, dataset=dataset),
                     prepare_source=prepare, batch_sizes=batch_sizes or stage.registered.coverage.BATCH,
                     reference_branches=reference,
                     training_endpoints=training_endpoints if extra_loss_factory is None else supplemented_endpoints,
                     training_readout=training_readout)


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
        d = args.dataset
        cache = PurePosixPath(stage.registered.coverage.RUNS[d])
        base.publish(args.repo, args.output, args.context, args.ssh_config, d, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=history(d),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id'] != RUNS[d]:
        raise ValueError('Unexpected source-calibrated Practical run')
    anchor = stage.registered.projected.ANCHORS[d]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        select = partial(stage.panel, seeds=PANEL_SEEDS, panels=history, wisig_prior_count=3800)
        run_stages(args.runtime, rt, __spec__.name, select, gpu_index=GPUS[d])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(TrustedStageRecovery, anchor=anchor), routing=stage.ROUTING)
    else:
        fit(rt, smoke=args.action == 'smoke', anchor=anchor)


if __name__ == '__main__':
    main()
