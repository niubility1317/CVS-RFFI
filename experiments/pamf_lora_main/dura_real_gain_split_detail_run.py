"""Train two source detail heads and predict a preregistered disjoint risk screen."""

import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_lifted_detail_run as prior
from experiments.pamf_lora_main.dura_real_gain_split_detail import (
    CLEAN_LIMIT, PRACTICAL_LIMIT, SplitDetailRecovery, apply_head, clean_loss, practical_loss,
)
from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import ROUTING


base, source = prior.base, prior.source
RUNS = {'lora': '20261202-phase1-lora-r17-split-detail-s2026121041-r02',
        'wisig': '20261202-phase1-wisig-r17-split-detail-s2026121049-r01'}
FIT_SEEDS = {'lora': 2026121041, 'wisig': 2026121049}
PANEL_SEEDS = {'lora': 2026121043, 'wisig': 2026121051}
GPUS = {'lora': 5, 'wisig': 1}
MINIMUM_FREE_MIB = prior.MINIMUM_FREE_MIB
COUNTS, RECEIVERS = prior.COUNTS, prior.RECEIVERS
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=PANEL_SEEDS)
BLOCK, VIEWS, EXTRAS, EPOCHS = prior.BLOCK, prior.VIEWS, prior.EXTRAS, prior.EPOCHS
RISK_PANEL = prior.screens.panels.RUNS
LORA_EXCLUSION = prior.screens.panels.LORA_EXCLUSION
WISIG_EXCLUSIONS = (
    '20261202-phase1-unified-r17-stage-readout-s2026122411-r02/wisig/panel.json',
    '20261202-phase1-unified-r17-spectral-components-s2026122591-r01/wisig/panel.json',
    '20261202-phase1-unified-r17-budget-stage-s2026122301-r04/wisig/panel.json',
)


def eligible_positions(count, *excluded):
    for values in excluded:
        if (values.ndim != 1 or values.dtype.kind not in 'iu' or len(np.unique(values)) != len(values)
                or ((values < 0) | (values >= count)).any()):
            raise ValueError('Expected unique original blinded positions')
    return np.setdiff1d(np.arange(count), np.concatenate(excluded))


def panel(rt):
    dataset = rt['dataset']
    runs = Path(rt['project']) / 'runs'
    old = prior.screens.panel(rt)
    rng = np.random.default_rng(PANEL_SEEDS[dataset])
    count = COUNTS[dataset]
    common = dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RECEIVERS[dataset], count=count,
                  seed=PANEL_SEEDS[dataset], historic_exposure=True, historical_receiver_fully_screened=True)
    if dataset == 'lora':
        first = np.load(runs / LORA_EXCLUSION, allow_pickle=False)
        second = np.asarray(old['blind_order_indices'])
        eligible = eligible_positions(2000, first, second)
        if first.shape != (480,) or second.shape != (600,) or len(eligible) != 920:
            raise ValueError('Expected the complement of the recorded N210-2 development screens')
        rows = rng.choice(eligible, count, replace=False)
        return dict(common, blind_order_indices=rows.tolist(), listed_excluded_count=1080,
                    excluded_panels=[LORA_EXCLUSION, RISK_PANEL[dataset]])

    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    known = receiver_indices(ids, 2)
    known_ids = set(ids[known].tolist())
    excluded = set()
    for value, size in [(old, 600), *((read(runs / name), 1200) for name in WISIG_EXCLUSIONS)]:
        seen = set(value['physical_ids'])
        if len(seen) != size or value['receiver'] not in ('14-7', 'index-2') or not seen <= known_ids:
            raise ValueError('Expected an earlier blinded panel on registered WiSig 14-7')
        excluded.update(seen)
    eligible = known[~np.isin(ids[known], tuple(excluded))]
    rows = rng.choice(eligible, count, replace=False)
    return dict(common, physical_ids=ids[rows].tolist(), reference_indices=rows.tolist(),
                listed_excluded_count=len(excluded), excluded_panels=[RISK_PANEL[dataset], *WISIG_EXCLUSIONS])


def expected(dataset):
    proof = prior.expected(dataset)
    return dict(proof, method='split_clean_practical_lifted_detail', seed=FIT_SEEDS[dataset],
                initialization='two_fresh_detail_nets', edit_limit=PRACTICAL_LIMIT, clean_edit_limit=CLEAN_LIMIT,
                clean_edit_fraction=CLEAN_LIMIT / PRACTICAL_LIMIT, practical_phase_regret_weight=.75,
                routing='source_clean_variance_envelope')


def source_step(model, bank, clean, rows):
    values = tuple(value.index_select(1, rows) for value in bank[:3])
    source_target = clean.index_select(0, rows)
    stable = apply_head(model.detail, *(x[2] for x in values), CLEAN_LIMIT)
    clean_risk = clean_loss(stable, source_target, values[1][2])
    clean_risk.backward()
    practical = apply_head(model.practical, *(x[:2].flatten(0, 1) for x in values), PRACTICAL_LIMIT)
    practical_risk = practical_loss(practical.unflatten(0, (2, len(rows))), source_target, values[1][:2])
    practical_risk.backward()
    return torch.stack((clean_risk.detach(), practical_risk.detach()))


def fit(rt, *, smoke):
    numerical_policy()
    dataset, root = rt['dataset'], Path(rt['run_root'])
    proof = expected(dataset)
    t0 = monotonic()
    torch.manual_seed(FIT_SEEDS[dataset])
    _, _, ids, original, _ = base.bind_source(rt, teacher_factory=lambda *args: None)
    _, waves, _, _ = source.fingerprint.checked_pair_cache(rt, ids, proof)
    per = proof['source_per_session']
    if smoke:
        waves = tuple(x[::per][:3] for x in waves)
    batch = min(BLOCK[dataset], len(waves[0]))
    model = SplitDetailRecovery(original, proof['source_anchor']).to(base.DEVICE).eval()
    proof.update(prior.screens.cache_run.calibrate(model, waves, per, batch, smoke=smoke))
    if smoke:
        prior.check_anchor(original, model, waves[1].to(base.DEVICE), dataset)
    bank, clean = prior.prepare(model, waves, batch, dataset)
    if not all(bool(x.isfinite().all()) for x in bank):
        raise FloatingPointError('Nonfinite legal source cues')
    torch.cuda.synchronize()
    began = monotonic()
    clean_params = list(model.detail.parameters())
    practical_params = list(model.practical.parameters())
    params = clean_params + practical_params
    generator = torch.Generator(device=base.DEVICE).manual_seed(FIT_SEEDS[dataset])
    optimizer = torch.optim.AdamW(params, lr=6e-4, weight_decay=1e-4)
    model.detail.train()
    model.practical.train()
    history = []
    steps = 0
    for epoch in range(1 if smoke else EPOCHS):
        order = torch.randperm(len(clean), generator=generator, device=base.DEVICE).split(batch)
        total = torch.zeros(2, device=base.DEVICE)
        for rows in order:
            optimizer.zero_grad(set_to_none=True)
            total += source_step(model, bank, clean, rows)
            torch.nn.utils.clip_grad_norm_(clean_params, 1., error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(practical_params, 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        history.append((total / len(order)).tolist())
        print('SPLIT_DETAIL_SOURCE_FIT', dataset, epoch+1, steps, history[-1], flush=True)
    model.eval()
    sample = torch.cat((waves[0][:2], waves[1][:2])).to(base.DEVICE)
    with torch.no_grad():
        output, local, anchor, dose = model.recover(sample)
        if not all(bool(x.isfinite().all()) for x in (output, local, anchor, dose)) or bool((dose > PRACTICAL_LIMIT+1e-6).any()):
            raise FloatingPointError('Expected finite native output within the new edit limits')
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', dataset, flush=True)
        return
    proof.update(parameters=sum(p.numel() for p in model.parameters()), trained_parameters=sum(p.numel() for p in params),
                 optimizer_updates=steps, clean_practical_loss_per_epoch=history, preparation_seconds=began-t0,
                 fit_seconds=monotonic()-began, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write(root/'fit.json', proof)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    publish = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--'+name, type=Path, required=True)
    publish.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = p.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = source.registered.coverage.RUNS[dataset]
        extra = (LORA_EXCLUSION,) if dataset == 'lora' else WISIG_EXCLUSIONS
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(RISK_PANEL[dataset],),
                     additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt', *extra))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected split-detail run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[dataset], minimum_free_mib=MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapt = partial(SplitDetailRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS, views=VIEWS,
                     adapt=adapt, routing=ROUTING, screen_anchor='posterior')
    else:
        fit(rt, smoke=args.action=='smoke')


if __name__ == '__main__':
    main()
