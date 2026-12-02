"""Calibrate a source-only clean bypass and screen the held-observation fusion."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_coarse_projection_run as paired_panel
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as coverage
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage_run as cached
from experiments.pamf_lora_main.dura_real_gain_held_observation import (
    HOLDOUT_OFFSETS,
    HOLDOUT_PERIOD,
    MAX_DOSE,
    MAX_EDIT,
    RIDGE,
    ROUTING,
    HeldObservationFusion,
)
from experiments.pamf_lora_main.dura_real_gain_unified_projected_output_run import ANCHORS


RUNS = {'lora': '20261202-phase1-lora-held-observation-s2026120701-r01',
        'wisig': '20261202-phase1-wisig-held-observation-s2026120709-r01'}
CALIBRATION_SEEDS = {'lora': 2026120701, 'wisig': 2026120709}
PER_SESSION = {'lora': 96, 'wisig': 64}
GPUS = {'lora': 1, 'wisig': 5}
SOURCE_CHUNKS = {'lora': 16, 'wisig': 128}
POLICY, COUNTS, RECEIVERS = paired_panel.POLICY, paired_panel.COUNTS, paired_panel.RECEIVERS
EXTRAS = (('frozen_real_gain', 'refit_local_'), ('frozen_r17', 'refit_posterior_'))
CLEAN_QUANTILE = .95


def panel(rt):
    dataset = rt['dataset']
    value = read(Path(rt['project']) / 'runs' / paired_panel.RUNS[dataset] / 'panel.json')
    if (value['status'], value['dataset'], value['receiver'], value['count'], value['seed']) != (
            'FIXED_BEFORE_PREDICTION', dataset, RECEIVERS[dataset], COUNTS[dataset], paired_panel.PANEL_SEEDS[dataset]):
        raise ValueError('Expected the registered held-observation screen panel')
    return value


def expected(dataset):
    return dict(status='SOURCE_FROZEN', dataset=dataset, method='unified_held_observation_real_gain_r17',
                parent=base.PARENT, source_cache=cached.RUNS[dataset], source_anchor=ANCHORS[dataset],
                seed=CALIBRATION_SEEDS[dataset], source_sessions=cached.SESSION_COUNTS[dataset],
                source_per_session=PER_SESSION[dataset], clean_quantile=CLEAN_QUANTILE, trainable_parameters=0,
                holdout_period=HOLDOUT_PERIOD, holdout_offsets=list(HOLDOUT_OFFSETS), ridge=RIDGE,
                max_dose=MAX_DOSE, max_edit=MAX_EDIT, routing=ROUTING, acquired_observations_per_packet=1,
                F_teacher=None, hard_pseudolabels=0, source_tx_reads=0, source_v_reads=0,
                target_reads=0, target_statistics_reads=0)


def source_subset(rt, ids, *, smoke):
    dataset = rt['dataset']
    path = Path(rt['project']) / 'runs' / cached.RUNS[dataset]
    receipt = read(path / 'fit.json')
    if any(receipt.get(k) != v for k, v in cached.expected(dataset).items()):
        raise ValueError('Expected the verified source-only coverage cache')
    artifact = torch.load(path / 'legal-source-pairs.pt', map_location='cpu', weights_only=True)
    groups, per = cached.SESSION_COUNTS[dataset], cached.PER_SESSION[dataset]
    rows = np.asarray(artifact['physical_u_rows'], dtype=np.int64)
    assigned = np.repeat(np.arange(groups), per)
    if (rows.shape != assigned.shape or len(np.unique(rows)) != len(rows) or not np.isin(rows, np.asarray(ids)).all()
            or not np.array_equal(artifact['source_group_rows'], assigned) or artifact['namespace'] != coverage.NAMESPACE):
        raise ValueError('Source cache does not match the permitted U and session contract')
    count = 1 if smoke else PER_SESSION[dataset]
    rng = np.random.default_rng(CALIBRATION_SEEDS[dataset])
    selected = np.concatenate([i * per + rng.choice(per, count, replace=False) for i in range(groups)])
    subset = torch.tensor(selected.tolist(), dtype=torch.long)
    clean, practical = (artifact[key] for key in ('clean', 'left'))
    width = 8192 if dataset == 'lora' else 256
    if any(z.shape != (len(rows), width) or z.dtype != torch.complex64 for z in (clean, practical)):
        raise ValueError('Expected native legal source observations')
    return (z.index_select(0, subset).to(base.DEVICE) for z in (clean, practical))


@torch.no_grad()
def fit(rt, *, smoke):
    numerical_policy()
    dataset = rt['dataset']
    started = monotonic()
    _, _, ids, parent, _ = base.bind_source(rt, teacher_factory=lambda *_: None)
    candidate = HeldObservationFusion(parent, ANCHORS[dataset]).to(base.DEVICE).eval()
    clean, practical = source_subset(rt, ids, smoke=smoke)
    loaded_at = monotonic()
    if smoke:
        candidate.clean_limit.fill_(-1.)
        result, local, posterior, _ = base.native_parts(candidate, practical[:1], dataset, routing=ROUTING)
        if not all(bool(z.isfinite().all()) for z in (result, local, posterior)):
            raise FloatingPointError('Expected finite outputs with a real source observation')
        candidate.clean_limit.fill_(float('inf'))
        result, local, posterior, _ = base.native_parts(candidate, clean[:1], dataset, routing=ROUTING)
        anchor, _ = candidate.ordered(local, posterior)
        torch.testing.assert_close(result, anchor, rtol=0, atol=0)
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', dataset, flush=True)
        return

    source_scores = torch.cat([candidate.anchor_edit(block, candidate.anchor_only(block))
                               for block in clean.split(SOURCE_CHUNKS[dataset])])
    if not source_scores.isfinite().all():
        raise FloatingPointError('Nonfinite source clean calibration')
    limits = torch.quantile(source_scores.reshape(cached.SESSION_COUNTS[dataset], -1), CLEAN_QUANTILE, dim=1)
    candidate.clean_limit.copy_(limits.max())
    proof = expected(dataset)
    proof.update(source_U=len(clean), parameters=sum(p.numel() for p in candidate.parameters()),
                 preparation_seconds=loaded_at - started, fit_seconds=monotonic() - loaded_at,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated(), clean_limit=float(candidate.clean_limit))
    print('HELD_OBSERVATION_SOURCE_FROZEN', dataset, len(clean), proof['clean_limit'], flush=True)
    root = Path(rt['run_root'])
    with (root / 'model.pt').open('xb') as stream:
        torch.save(dict(model=candidate.state_dict(), proof=proof), stream)
    write(root / 'fit.json', proof)

    first = practical[:SOURCE_CHUNKS[dataset]]
    active = (candidate.anchor_edit(first, candidate.anchor_only(first)) > candidate.clean_limit).nonzero().flatten()
    selected = first.index_select(0, active[:1]) if len(active) else first[:1]
    for _ in range(4):
        candidate.recover(selected)
    torch.cuda.synchronize()
    samples = []
    for _ in range(12):
        begin = monotonic()
        candidate.recover(selected)
        torch.cuda.synchronize()
        samples.append(1000 * (monotonic() - begin))
    write(root / 'source-practical-recovery-b1.json', dict(source_only=True, active_mask_path=bool(len(active)),
          warmups=4, trials=len(samples), median_ms=float(np.median(samples)), p95_ms=float(np.quantile(samples, .95))))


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
        cache = PurePosixPath(cached.RUNS[dataset])
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(paired_panel.RUNS[dataset],),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected held-observation run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[dataset])
    elif args.action == 'predict':
        anchor = ANCHORS[dataset]
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(HeldObservationFusion, anchor=anchor), routing=ROUTING, screen_anchor=anchor)
    else:
        fit(rt, smoke=args.action == 'smoke')


if __name__ == '__main__':
    main()
