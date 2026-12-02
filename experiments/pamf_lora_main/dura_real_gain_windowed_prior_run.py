"""Release and independently score the native windowed real-gain prior."""

import argparse
from functools import partial
import os
from pathlib import Path

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_coupled_solve_run as shared
from experiments.pamf_lora_main.dura_real_gain_windowed_prior import (
    BANDS, FFT_SIZE, HOP, MAX_EDIT, MAX_GAIN, MAX_PRIOR, MAX_SOLVE_STEP, PAIR_WEIGHT,
    PHASE_WEIGHT, SPECTRUM_WEIGHT, STAGES, WindowedPriorRecovery, training_loss,
)


base = shared.base
RUNS = {'lora': '20261202-phase1-lora-r17-windowed-prior-s2026121141-r01',
        'wisig': '20261202-phase1-wisig-r17-windowed-prior-s2026121149-r01'}
SEEDS = {'lora': 2026121141, 'wisig': 2026121149}
VIEWS = {'lora': ('clean', 'practical_low_urban'), 'wisig': ('clean', 'practical_low_suburban')}
POLICY, COUNTS, RECEIVERS = shared.POLICY, shared.COUNTS, shared.RECEIVERS
EXTRAS = (('prior_only', 'refit_local_'),)


def expected(dataset):
    return dict(shared.detail.expected(dataset), method='two_stage_windowed_real_prior',
                seed=SEEDS[dataset], initialization='fresh_window_prior_and_clean_detail',
                source_observation_storage='host', fft_size=FFT_SIZE, fft_hop=HOP, bands=BANDS,
                practical_stages=STAGES, cg_per_stage=2, prior_gain_limit=MAX_GAIN,
                prior_edit_limit=MAX_PRIOR, physical_step_limit=MAX_SOLVE_STEP, practical_edit_limit=MAX_EDIT,
                practical_spectrum_weight=SPECTRUM_WEIGHT, practical_closure_weight=PHASE_WEIGHT,
                practical_consistency_weight=PAIR_WEIGHT, control='same_weight_no_extra_physical_step')


def group_scores(predictions, labels, groups, views):
    output = {}
    for group in np.unique(groups):
        mask = groups == group
        details = {}
        for view in views:
            correct = {key: (value[view][mask] == labels[mask]) for key, value in predictions.items()}
            cand = correct['candidate']
            comparisons = {key: dict(repaired=int((cand & ~value).sum()), harmed=int((~cand & value).sum()))
                           for key, value in correct.items() if key != 'candidate'}
            for record in comparisons.values():
                record['net'] = record['repaired'] - record['harmed']
            details[view] = dict(accuracy_percent={key: float(100*value.mean()) for key,value in correct.items()},
                                 candidate_minus=comparisons)
        output[str(group)] = dict(count=int(mask.sum()), views=details)
    return output


def score(args, *, comparison='prior_only', policy=POLICY, view_sets=VIEWS, require_original_anchor=False):
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as evaluation
    from experiments.pamf_lora_main.dura_real_gain_r07_input_run import mechanism_readouts

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU score requires an unused output')
    dataset = args.dataset
    other = 'wisig' if dataset == 'lora' else 'lora'
    views = view_sets[dataset]
    counts = policy['counts']
    readouts = ((comparison, 'refit_local_'),)
    panel, values = screen.frozen(args.screen, dataset, **policy, views=views)
    _, other_values = screen.frozen(args.other_screen, other, **policy, views=view_sets[other])
    mechanism_readouts(other_values, other, extra=readouts, counts=counts, views=view_sets[other])
    extra = mechanism_readouts(values, dataset, extra=readouts, counts=counts, views=views)

    def summarize(kind, predictions, labels, *, receiver, seed):
        stats = evaluation.finish(kind, predictions, labels, receiver=receiver, seed=seed, views=views)
        stats['clean_pairs'] = {name: evaluation.paired(predictions['candidate']['clean'], other['clean'], labels, seed)
                               for name,other in predictions.items() if name != 'candidate'}
        if require_original_anchor:
            difficulty = views[1].removeprefix('practical_') + '_pairs'
            anchor_pass = stats[difficulty]['original_anchor']['passes'] and stats['clean_net']['original_anchor'] >= -1
            stats['promote'] = stats['promote'] and anchor_pass
            stats['criterion'] += '; same gain and clean net >=-1 against original anchor'
        stats['by_tx'] = group_scores(predictions, labels, labels, views)
        if kind == 'wisig':
            truth = read(args.project/'runs'/'20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json')
            rows = [truth[physical] for physical in panel['physical_ids']]
            actual = {str(row['receiver']) for row in rows}
            if actual != {'14-7'}:
                raise ValueError('Expected the registered WiSig receiver hardware')
            dates = np.asarray([str(row['day']) for row in rows])
            stats['by_day'] = group_scores(predictions, labels, dates, views)
        return stats

    fn = evaluation.score_lora if dataset == 'lora' else evaluation.score_wisig
    result = fn(args, panel, {v:values[v] for v in views}, additional=extra, summarize=summarize, views=views)
    result['mechanism'] = {v:{f'decision_changes_vs_{comparison.removesuffix("_only")}':int((values[v] != values['refit_local_'+v]).sum()),
                              'decision_changes_vs_anchor':int((values[v] != values['anchor_'+v]).sum()),
                              'median_relative_iq_edit':float(np.arctanh(np.median(values['dose_'+v])))}
                           for v in views}
    write(args.output, result)
    print('NATIVE_INDEPENDENT_SCORED', dataset, args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub, truth = sub.add_parser('publish'), sub.add_parser('score')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name, required=True, type=Path)
    for name in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+name, type=Path, required=name in ('screen','other-screen','output'))
    for action in (pub,truth):
        action.add_argument('--dataset',required=True,choices=tuple(RUNS))
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = shared.source.registered.coverage.RUNS[dataset]
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(shared.prior.screens.RUNS[dataset],),
                     additional_sources=(f'{cache}/fit.json',f'{cache}/legal-source-pairs.pt'))
        return
    if args.action == 'score':
        score(args)
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected windowed prior run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, shared.prior.panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapt = partial(WindowedPriorRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS, views=VIEWS[dataset],
                     adapt=adapt, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        shared.fit(rt, smoke=args.action == 'smoke', architecture=WindowedPriorRecovery,
                   contract=expected, objective=training_loss)


if __name__ == '__main__':
    main()
