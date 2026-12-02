"""Train the shared multiscale detail recovery and freeze the Practical screen."""

import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_observed_noise_run as screens
from experiments.pamf_lora_main.dura_real_gain_lifted_detail import (
    CLEAN_SCALE, CLOSURE_WEIGHT, LAGS, LEVELS, MAX_EDIT, ROUTING, LiftedRecovery, source_loss,
)


base, source = screens.base, screens.source
RUNS = {'lora': '20261202-phase1-lora-r17-lifted-detail-s2026121011-r01',
        'wisig': '20261202-phase1-wisig-r17-lifted-detail-s2026121019-r01'}
FIT_SEEDS = {'lora': 2026121011, 'wisig': 2026121019}
GPUS = {'lora': 3, 'wisig': 1}
MINIMUM_FREE_MIB = {'lora': 12288, 'wisig': 6144}
POLICY, RECEIVERS, COUNTS = screens.POLICY, screens.RECEIVERS, screens.COUNTS
BLOCK, EXTRAS, VIEWS = screens.BLOCK, screens.EXTRAS, screens.VIEWS
EPOCHS = 3


def expected(dataset):
    coverage = source.registered.coverage
    sessions, per = coverage.SESSION_COUNTS[dataset], coverage.PER_SESSION[dataset]
    anchor = 'real_gain' if dataset == 'lora' else 'posterior'
    return dict(status='SOURCE_FROZEN', method='multiscale_lifted_detail', dataset=dataset, source_anchor=anchor,
                parent=base.PARENT, parent_formal=base.FORMAL_PARENT, R02_R07_frozen=True,
                frozen_original_R17_stages=0 if dataset == 'lora' else 3,
                source_pairs_run=coverage.RUNS[dataset], source_sessions=sessions, source_per_session=per,
                source_U=sessions * per, source_views=2, levels=LEVELS, phase_closure_lags=list(LAGS),
                phase_closure_weight=CLOSURE_WEIGHT, clean_edit_fraction=CLEAN_SCALE, edit_limit=MAX_EDIT,
                seed=FIT_SEEDS[dataset], epochs=EPOCHS, fit_batch=BLOCK[dataset], initialization='fresh_detail_net',
                source_tx_reads=0, source_v_reads=0, target_reads=0, target_statistics_reads=0,
                hard_pseudolabels=0, teacher_used_for_fit=False)


@torch.no_grad()
def prepare(model, waves, batch, dataset, *, cache_device=None):
    clean, left, right = waves
    n = len(clean)
    bank = None
    storage = base.DEVICE if cache_device is None else cache_device
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        values = torch.cat((left[start:stop], right[start:stop], clean[start:stop])).to(base.DEVICE)
        features, anchor, factor, limit, _ = model.cues(values)
        if bank is None:
            bank = tuple(torch.empty((3,n,*x.shape[1:]),device=storage,dtype=x.dtype)
                         for x in (features,anchor,factor,limit))
        for cached, value in zip(bank, (features, anchor, factor, limit), strict=True):
            cached[:,start:stop].copy_(value.unflatten(0,(3,stop-start)))
        if start == 0 or stop % 960 == 0 or stop == n:
            print('LIFTED_DETAIL_SOURCE_STATS', dataset, stop, n, flush=True)
    return bank, clean.to(storage)


def restore_batch(model, bank, index):
    selected = tuple(value.index_select(1, index).flatten(0, 1) for value in bank)
    result = model.correct(*selected).unflatten(0, (3, len(index)))
    return result, selected[1].unflatten(0, (3, len(index)))


@torch.no_grad()
def check_anchor(original, model, sample, dataset):
    restored, local, anchor, dose = model.recover(sample)
    _, orig_local, orig_r17, _ = base.native_parts(original, sample, dataset)
    torch.testing.assert_close(restored, anchor, rtol=0, atol=0)
    torch.testing.assert_close(local, orig_local, rtol=3e-4, atol=1e-5)
    torch.testing.assert_close(anchor, orig_local if dataset == 'lora' else orig_r17, rtol=3e-4, atol=1e-5)
    torch.testing.assert_close(dose, torch.zeros_like(dose), rtol=0, atol=0)


def fit(rt, *, smoke):
    numerical_policy()
    d, root = rt['dataset'], Path(rt['run_root'])
    proof = expected(d)
    t0 = monotonic()
    torch.manual_seed(FIT_SEEDS[d])
    _, _, ids, original, _ = base.bind_source(rt, teacher_factory=lambda *args: None)
    _, waves, _, _ = source.fingerprint.checked_pair_cache(rt, ids, proof)
    per = proof['source_per_session']
    if smoke:
        waves = tuple(x[::per][:3] for x in waves)
    model = LiftedRecovery(original, proof['source_anchor']).to(base.DEVICE).eval()
    batch = min(BLOCK[d], len(waves[0]))
    proof.update(screens.cache_run.calibrate(model, waves, per, batch, smoke=smoke))
    if smoke:
        check_anchor(original, model, waves[1].to(base.DEVICE), d)
    bank, clean = prepare(model, waves, batch, d)
    if not all(bool(x.isfinite().all()) for x in bank):
        raise FloatingPointError('Nonfinite frozen source features')
    torch.cuda.synchronize()
    began = monotonic()
    generator = torch.Generator(device=base.DEVICE).manual_seed(FIT_SEEDS[d])
    optimizer = torch.optim.AdamW(model.detail.parameters(), lr=6e-4, weight_decay=1e-4)
    model.detail.train()
    losses = []
    updates = 0
    for epoch in range(1 if smoke else EPOCHS):
        order = torch.randperm(len(clean), generator=generator, device=base.DEVICE).split(batch)
        total = torch.zeros((), device=base.DEVICE)
        for rows in order:
            output, anchor = restore_batch(model, bank, rows)
            loss = source_loss(output, clean.index_select(0, rows), anchor)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.detail.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
            updates += 1
        losses.append(float(total) / len(order))
        print('LIFTED_DETAIL_SOURCE_FIT', d, epoch+1, updates, losses[-1], flush=True)
    model.eval()
    with torch.no_grad():
        output, local, anchor, dose = model.recover(waves[1][:2].to(base.DEVICE))
        if not all(bool(x.isfinite().all()) for x in (output, local, anchor, dose)) or bool((dose > MAX_EDIT+1e-6).any()):
            raise FloatingPointError('Expected valid native waveform and bounded detail edit')
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', d, flush=True)
        return
    proof.update(parameters=sum(p.numel() for p in model.parameters()),
                 trained_parameters=sum(p.numel() for p in model.detail.parameters()), optimizer_updates=updates,
                 source_loss_per_epoch=losses, preparation_seconds=began-t0, fit_seconds=monotonic()-began,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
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
        d = args.dataset
        cache = source.registered.coverage.RUNS[d]
        base.publish(args.repo, args.output, args.context, args.ssh_config, d, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(screens.panels.RUNS[d],),
                     additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt'))
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id'] != RUNS[d]:
        raise ValueError('Unexpected multiscale detail run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, screens.panel, gpu_index=GPUS[d], minimum_free_mib=MINIMUM_FREE_MIB[d])
    elif args.action == 'predict':
        adapt = partial(LiftedRecovery, anchor=expected(d)['source_anchor'])
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS, views=VIEWS,
                     adapt=adapt, routing=ROUTING, screen_anchor='posterior')
    else:
        fit(rt, smoke=args.action == 'smoke')


if __name__ == '__main__':
    main()
