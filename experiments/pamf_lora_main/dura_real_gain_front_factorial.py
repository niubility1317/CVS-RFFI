"""Replay the fitted WiSig frontend with original R02 or R07 while preserving all other weights."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_supervised_front_run as fitted
from experiments.pamf_lora_main.dura_real_gain_supervised_front import SupervisedFrontRecovery, fixed_front_control


early = fitted.earlier
DATASET = early.DATASET
RUN = '20261202-diagnostic-wisig-front-factorial-s2026121459-r01'
PARENT = fitted.RUNS[DATASET]
VIEWS = early.VIEWS
EXTRA = {'trained_r02_only': 'trained_r02_', 'trained_r07_only': 'trained_r07_'}
ARMS = ('original_frontend', 'trained_r02_only', 'trained_r07_only', 'candidate')


def panel(rt):
    previous = Path(rt['project']) / 'runs' / PARENT
    if read(previous / 'state.json')['status'] != 'PREDICTIONS_FROZEN':
        raise ValueError('Expected an already fixed source checkpoint and complete diagnostic input panel')
    root = Path(rt['run_root'])
    for name in ('fit.json', 'model.pt'):
        (root / name).symlink_to((previous / name).resolve(strict=True))
    return read(previous / 'panel.json')


def factorial(predictions, labels, seed):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import paired

    old, coarse, action, both = ARMS
    edges = {'r02_at_old_r07': (coarse, old), 'r02_at_new_r07': (both, action),
             'r07_at_old_r02': (action, old), 'r07_at_new_r02': (both, coarse)}
    sample = np.random.default_rng(seed + 8).integers(0, len(labels), size=(2000, len(labels)))
    result = {}
    for view in VIEWS:
        hits = {name: (predictions[name][view] == labels).astype(np.int8) for name in ARMS}
        interaction = hits[both] - hits[coarse] - hits[action] + hits[old]
        bounds = 100. * np.quantile(interaction[sample].mean(1), (.025, .975))
        result[view] = dict(edges={key: paired(predictions[a][view], predictions[b][view], labels, seed)
                                   for key, (a, b) in edges.items()},
                            interaction=dict(net=int(interaction.sum()), difference_pp=float(100 * interaction.mean()),
                                             ci95_difference_pp=bounds.tolist()),
                            vs_dura={name: paired(predictions[name][view], predictions['dura'][view], labels, seed)
                                     for name in ARMS})
    return result


def score(args):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import frozen

    parent = args.project / 'runs' / PARENT
    exact, new = frozen(args.screen, DATASET, **fitted.POLICY, views=VIEWS)
    old_panel, old = frozen(parent, DATASET, **fitted.POLICY, views=VIEWS)
    keys = (*VIEWS, *(f'original_front_{view}' for view in VIEWS))
    if exact != old_panel or any(not np.array_equal(new[key], old[key]) for key in keys):
        raise ValueError('Both factorial endpoints must reproduce their earlier frozen decisions')
    early.score(args, policy=fitted.POLICY, ablations=dict(fitted.ABLATIONS, **EXTRA), analyze=factorial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='state', required=True)
    for state in ('dispatch', 'predict'):
        actions.add_parser(state).add_argument('runtime', type=Path)
    pub = actions.add_parser('publish')
    for arg in ('repo', 'context', 'output', 'ssh-config'):
        pub.add_argument('--' + arg, required=True, type=Path)
    truth = actions.add_parser('score')
    for arg in ('screen', 'output', 'project'):
        truth.add_argument('--' + arg, required=True, type=Path)
    args = parser.parse_args()
    if args.state == 'score':
        score(args)
        return
    if args.state == 'publish':
        early.base.publish(args.repo, args.output, args.context, args.ssh_config, DATASET,
                           runner=__spec__.name, runs_by_dataset={DATASET: RUN}, panel_history=(PARENT,),
                           additional_sources=tuple(f'{PARENT}/{x}' for x in ('fit.json', 'model.pt', 'state.json')))
        return
    rt = read(args.runtime)
    if rt['dataset'] != DATASET or rt['run_id'] != RUN:
        raise ValueError('Unexpected WiSig frontend diagnostic run')
    if args.state == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=fitted.GPU,
                   minimum_free_mib=8192, stages=('predict',))
    else:
        early.predict(rt, architecture=SupervisedFrontRecovery, fit_contract=fitted.expected,
                      front_control_factory=fixed_front_control,
                      extra_controls=((EXTRA['trained_r02_only'], partial(fixed_front_control, restore_coarse=False)),
                                      (EXTRA['trained_r07_only'], partial(fixed_front_control, restore_action=False))))


if __name__ == '__main__':
    main()
