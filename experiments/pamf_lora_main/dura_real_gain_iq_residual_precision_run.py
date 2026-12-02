"""Screen I/Q residual covariance on fixed LoRa and WiSig Practical panels."""

import argparse
from pathlib import Path

import numpy as np

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_prior_time_grid_run as paired
from experiments.pamf_lora_main.dura_real_gain_iq_residual_precision import (
    MAX_CONJUGATE, POWER_CLIP, ResidualQuadraturePrecision,
)


RUNS = {'lora': '20261203-phase1-lora-iq-residual-precision-s2026120321-r01',
        'wisig': '20261203-phase1-wisig-iq-residual-precision-s2026120329-r01'}
SEEDS = {'lora': 2026120321, 'wisig': 2026120329}
POLICY = dict(paired.POLICY, seeds=SEEDS)
LORA_PANELS = (paired.LORA_PANEL, paired.RUNS['lora'])
WISIG_PANELS = (*paired.WISIG_PANELS, paired.RUNS['wisig'])
DESIGN = dict(residual_pairs='nonoverlapping_adjacent_differences', halves=2,
              relative_power_clip=POWER_CLIP, conjugate_limit=MAX_CONJUGATE,
              preserve_mean_precision=True, modified_stages=[1, 2, 3])


class LoRaQuadraturePrecision(ResidualQuadraturePrecision, paired.recent.echo.EchoRecalibratedRecovery):
    pass


class WiSigQuadraturePrecision(ResidualQuadraturePrecision, paired.echo_identity.EchoIdentityRecovery):
    pass


CANDIDATES = {'lora': LoRaQuadraturePrecision, 'wisig': WiSigQuadraturePrecision}


def panel(rt):
    dataset = rt['dataset']
    count = POLICY['counts'][dataset]
    if dataset == 'wisig':
        return paired.panels.panel(rt, excluded_panels=WISIG_PANELS, excluded_count=3600,
                                   count=count, seed=SEEDS[dataset])
    runs = Path(rt['project']) / 'runs'
    excluded = []
    for name in LORA_PANELS:
        old = read(runs / name / 'panel.json')
        rows = np.asarray(old['blind_order_indices'], dtype=np.int64)
        if (old['status'] != 'FIXED_BEFORE_PREDICTION' or old['receiver'] != POLICY['receivers'][dataset]
                or rows.shape != (old['count'],) or ((rows < 0) | (rows >= 2000)).any()):
            raise ValueError('Expected both earlier fixed N210-3 panels')
        excluded.extend(rows.tolist())
    if len(excluded) != 1400 or len(set(excluded)) != 1400:
        raise ValueError('Expected 1,400 distinct earlier N210-3 positions')
    pool = np.setdiff1d(np.arange(2000), excluded)
    chosen = np.random.default_rng(SEEDS[dataset]).choice(pool, count, replace=False)
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=POLICY['receivers'][dataset],
                count=count, seed=SEEDS[dataset], historic_exposure=True, blind_order_indices=chosen.tolist(),
                excluded_panels=list(LORA_PANELS), excluded_physical_count=len(excluded))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for stage in ('dispatch', 'predict'):
        stages.add_parser(stage).add_argument('runtime', type=Path)
    publish = stages.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, type=Path, required=True)
    truth = stages.add_parser('score')
    for name in ('screen', 'other-screen', 'output', 'project', 'control-root', 'historical-root', 'dataset-root'):
        truth.add_argument('--' + name, type=Path, required=name in ('screen', 'other-screen', 'output'))
    for sub in (publish, truth):
        sub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.stage == 'score':
        paired.score(args, policy=POLICY, parent_name='isotropic_parent')
        return
    if args.stage == 'publish':
        dataset = args.dataset
        history = LORA_PANELS if dataset == 'lora' else WISIG_PANELS
        parent = paired.PARENTS[dataset]
        paired.base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                            runs_by_dataset=RUNS, panel_history=history,
                            additional_sources=(f'{parent}/fit.json', f'{parent}/model.pt'))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected registered I/Q precision run')
    if args.stage == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=paired.GPUS[dataset], stages=('predict',))
    else:
        paired.predict(rt, candidate_types=CANDIDATES, design=DESIGN, policy=POLICY)


if __name__ == '__main__':
    main()
