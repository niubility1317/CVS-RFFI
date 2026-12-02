"""Test a phase-preserving, observation-checked gain update from frozen parents."""

import argparse
from pathlib import Path

import numpy as np

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_iq_residual_precision_run as earlier
from experiments.pamf_lora_main import dura_real_gain_prior_time_grid_run as paired
from experiments.pamf_lora_main.dura_real_gain_phase_map_step import (
    BANDS, BAND_FLOOR, MAX_GAIN_EDIT, PhasePreservingMAPStep,
)


RUNS = {'lora': '20261203-phase1-lora-phase-preserving-map-step-s2026120331-r01',
        'wisig': '20261203-phase1-wisig-phase-preserving-map-step-s2026120339-r01'}
SEEDS = {'lora': 2026120331, 'wisig': 2026120339}
POLICY = dict(paired.POLICY, seeds=SEEDS, receivers={'lora': 'rtl_4', 'wisig': 'index-2'})
LORA_PANEL = '20261202-diagnostic-lora-rtl4-clean-source-support-s2026121201-r01'
WISIG_PANELS = (*earlier.WISIG_PANELS, earlier.RUNS['wisig'])
DESIGN = dict(bands=BANDS, relative_band_floor=BAND_FLOOR, max_real_gain_edit=MAX_GAIN_EDIT,
              partition='alternating_sample_indices', update='minimum_of_two_regularized_steps',
              phase_reference='fully_protected_parent_output', previous_stages_unchanged=True)


class LoRaPhaseMAPStep(PhasePreservingMAPStep, paired.recent.echo.EchoRecalibratedRecovery):
    pass


class WiSigPhaseMAPStep(PhasePreservingMAPStep, paired.echo_identity.EchoIdentityRecovery):
    pass


CANDIDATES = {'lora': LoRaPhaseMAPStep, 'wisig': WiSigPhaseMAPStep}


def panel(rt):
    dataset = rt['dataset']
    count, seed = POLICY['counts'][dataset], SEEDS[dataset]
    if dataset == 'wisig':
        return paired.panels.panel(rt, excluded_panels=WISIG_PANELS, excluded_count=4400, count=count, seed=seed)
    previous = read(Path(rt['project']) / 'runs' / LORA_PANEL / 'panel.json')
    rows = np.asarray(previous['blind_order_indices'], dtype=np.int64)
    if (previous['status'] != 'FIXED_BEFORE_PREDICTION' or previous['receiver'] != POLICY['receivers'][dataset]
            or rows.shape != (600,) or len(np.unique(rows)) != 600 or ((rows < 0) | (rows >= 2000)).any()):
        raise ValueError('Expected the registered RTL-4 Clean panel')
    pool = np.setdiff1d(np.arange(2000), rows)
    selected = np.random.default_rng(seed).choice(pool, count, replace=False)
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=POLICY['receivers'][dataset],
                count=count, seed=seed, historic_exposure=True, blind_order_indices=selected.tolist(),
                excluded_panels=[LORA_PANEL])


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
        truth.add_argument('--' + name, type=Path, required=name in ('screen', 'other-screen', 'output'))
    for sub in (publish, truth):
        sub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.stage == 'score':
        paired.score(args, policy=POLICY, parent_name='frozen_parent')
        return
    if args.stage == 'publish':
        dataset = args.dataset
        history = (LORA_PANEL,) if dataset == 'lora' else WISIG_PANELS
        parent = paired.PARENTS[dataset]
        paired.base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                            runs_by_dataset=RUNS, panel_history=history,
                            additional_sources=(f'{parent}/fit.json', f'{parent}/model.pt'))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected registered phase-preserving MAP step run')
    if args.stage == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=paired.GPUS[dataset], stages=('predict',))
    else:
        paired.predict(rt, candidate_types=CANDIDATES, design=DESIGN, policy=POLICY)


if __name__ == '__main__':
    main()
