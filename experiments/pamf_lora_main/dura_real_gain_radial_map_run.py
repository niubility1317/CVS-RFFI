"""Fit source shrinkage and evaluate the real-gain MAP on two historical risk receivers."""

import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_paired_spectrum_run as previous
from experiments.pamf_lora_main.dura_real_gain_radial_map import (
    BANDS, CG_STEPS, LIMIT, PAIR_WEIGHT, ROUTING, STAGES, RadialMAPRecovery, band_spectrum, paired_statistics,
)
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms


base, source = previous.base, previous.source
RUNS = {'lora': '20261202-phase1-lora-r17-radial-map-s2026120971-r02',
        'wisig': '20261202-phase1-wisig-r17-radial-map-s2026120979-r02'}
GPUS = {'lora': 3, 'wisig': 7}
MINIMUM_FREE_MIB = previous.MINIMUM_FREE_MIB
RECEIVERS = {'lora': 'n210_2', 'wisig': previous.RECEIVERS['wisig']}
COUNTS = previous.COUNTS
SEEDS = {'lora': 2026120971, 'wisig': previous.POLICY['seeds']['wisig']}
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=SEEDS)
VIEWS, EXTRAS, BLOCK = previous.VIEWS, previous.EXTRAS, previous.BLOCK
LORA_HISTORY = '20261202-phase1-unified-practical-priority-rx-s2026122161-r01'
LORA_EXCLUSION = f'{LORA_HISTORY}/lora/{RECEIVERS["lora"]}/positions.npy'


def panel(rt):
    d = rt['dataset']
    if d == 'wisig':
        return previous.panels.panel(rt)
    path = Path(rt['project']) / 'runs' / LORA_EXCLUSION
    old = np.load(path, allow_pickle=False)
    if (old.shape != (480,) or old.dtype.kind not in 'iu' or len(np.unique(old)) != 480
            or ((old < 0) | (old >= 2000)).any()):
        raise ValueError('Expected the earlier N210-2 panel in the original blind order')
    eligible = np.setdiff1d(np.arange(2000), old)
    selected = np.random.default_rng(SEEDS[d]).choice(eligible, COUNTS[d], replace=False)
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=d, receiver=RECEIVERS[d], count=COUNTS[d], seed=SEEDS[d],
                historic_exposure=True, blind_order_indices=selected.tolist(), excluded_panels=[LORA_HISTORY])


def expected(d):
    coverage = source.registered.coverage
    sessions, per = coverage.SESSION_COUNTS[d], coverage.PER_SESSION[d]
    anchor = 'real_gain' if d == 'lora' else 'posterior'
    return dict(status='SOURCE_FROZEN', method='positive_real_gain_radial_map', dataset=d, source_anchor=anchor,
                parent=base.PARENT, parent_formal=base.FORMAL_PARENT, R02_R07_frozen=True,
                original_R17_stages=0 if d == 'lora' else STAGES, original_R17_frozen=True,
                source_pairs_run=coverage.RUNS[d], source_sessions=sessions, source_per_session=per,
                source_U=sessions * per, source_views=2, binned_gains=BANDS, CG_STEPS=CG_STEPS,
                maximum_relative_spectral_gain=LIMIT, source_pair_weight=PAIR_WEIGHT, clean_weight=2.,
                fit_solver='source_bandwise_nonnegative_regression', optimizer_updates=0,
                source_tx_reads=0, source_v_reads=0, target_reads=0, target_statistics_reads=0,
                hard_pseudolabels=0, teacher_used_for_fit=False)


def source_components(model, raw):
    anchor, _, scale, _, _, spectrum, gain = model.evidence(raw)
    direction = spectrum * (gain * scale).unsqueeze(-1)
    return anchor, direction


def source_batch_statistics(model, clean, left, right):
    anchor_l, direction_l = source_components(model, left)
    anchor_r, direction_r = source_components(model, right)
    _, direction_c = source_components(model, clean)
    weights = rms(clean).reciprocal().unsqueeze(-1)
    return paired_statistics(direction_l * weights, direction_r * weights,
                             band_spectrum(clean - anchor_l) * weights,
                             band_spectrum(clean - anchor_r) * weights, direction_c * weights)


@torch.no_grad()
def fit(rt, *, smoke):
    numerical_policy()
    d, root = rt['dataset'], Path(rt['run_root'])
    proof = expected(d)
    t0 = monotonic()
    _, _, ids, original, _ = base.bind_source(rt, teacher_factory=lambda *args: None)
    _, waves, _, _ = source.fingerprint.checked_pair_cache(rt, ids, proof)
    per = proof['source_per_session']
    if smoke:
        waves = tuple(x[::per][:3] for x in waves)
    model = RadialMAPRecovery(original, proof['source_anchor']).to(base.DEVICE).eval()
    batch = min(BLOCK[d], len(waves[0]))
    proof.update(previous.calibrate(model, waves, per, batch, smoke=smoke))
    if smoke:
        sample = waves[1].to(base.DEVICE)
        result, local, anchor, _ = model.recover(sample)
        torch.testing.assert_close(result, anchor, rtol=0, atol=0)
        torch.testing.assert_close(local, original.packet(sample)[0], rtol=0, atol=0)
        if d == 'lora':
            torch.testing.assert_close(anchor, local, rtol=0, atol=0)

    torch.cuda.synchronize()
    start = monotonic()
    numerator = torch.zeros(BANDS, dtype=torch.float64, device=base.DEVICE)
    denominator = torch.zeros_like(numerator)
    chunks = zip(*(x.split(batch) for x in waves), strict=True)
    for i, trio in enumerate(chunks):
        clean, left, right = (x.to(base.DEVICE) for x in trio)
        n, m = source_batch_statistics(model, clean, left, right)
        numerator += n
        denominator += m
        used = min((i+1) * batch, len(waves[0]))
        if not i or used % 960 == 0 or used == len(waves[0]):
            print('RADIAL_MAP_SOURCE_FIT', d, used, len(waves[0]), flush=True)
    model.shrinkage.copy_((numerator / denominator.clamp_min(1e-10)).clamp(0., 1.))
    if not bool(model.shrinkage.isfinite().all()):
        raise FloatingPointError('Nonfinite source-fitted real gains')
    output, _, anchor, _ = model.recover(waves[1][:2].to(base.DEVICE))
    if not bool(output.isfinite().all()) or bool(
        ((output - anchor).norm(dim=-1) > LIMIT * anchor.norm(dim=-1) + 1e-5).any()
    ):
        raise ValueError('Expected a finite bounded edit in the native IQ coordinates')
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', d, flush=True)
        return
    proof.update(parameters=sum(p.numel() for p in model.parameters()) + BANDS, trained_parameters=BANDS,
                 preparation_seconds=start-t0, fit_seconds=monotonic()-start,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 fitted_gain_shrinkage=model.shrinkage.tolist())
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write(root/'fit.json', proof)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+name, type=Path, required=True)
    pub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = p.parse_args()
    if args.action == 'publish':
        d = args.dataset
        cache = source.registered.coverage.RUNS[d]
        history = () if d == 'lora' else (previous.panels.previous.WORST_RUNS[d],)
        additional = (f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt')
        if d == 'lora':
            additional += (LORA_EXCLUSION,)
        base.publish(args.repo, args.output, args.context, args.ssh_config, d, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=history, additional_sources=additional)
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id'] != RUNS[d]:
        raise ValueError('Unexpected real-gain MAP run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[d], minimum_free_mib=MINIMUM_FREE_MIB[d])
    elif args.action == 'predict':
        adapt = partial(RadialMAPRecovery, anchor=expected(d)['source_anchor'])
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS, views=VIEWS,
                     adapt=adapt, routing=ROUTING, screen_anchor='posterior')
    else:
        fit(rt, smoke=args.action == 'smoke')


if __name__ == '__main__':
    main()
