"""Train the observation suppression gain and test the registered native receivers."""

import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_paired_spectrum_run as cache_run
from experiments.pamf_lora_main import dura_real_gain_radial_map_run as panels
from experiments.pamf_lora_main.dura_real_gain_observed_noise import (
    BANDS, FFT_SIZE, HOP, MAX_EDIT, MAX_GAIN, ROUTING, ObservedNoiseRecovery, observation_loss,
)


base, source = cache_run.base, cache_run.source
RUNS = {'lora': '20261202-phase1-lora-r17-observed-noise-s2026120991-r01',
        'wisig': '20261202-phase1-wisig-r17-observed-noise-s2026120999-r01'}
FIT_SEEDS = {'lora': 2026120991, 'wisig': 2026120999}
GPUS = {'lora': 3, 'wisig': 1}
MINIMUM_FREE_MIB = panels.MINIMUM_FREE_MIB
POLICY = panels.POLICY
RECEIVERS, COUNTS = panels.RECEIVERS, panels.COUNTS
BLOCK, VIEWS, EXTRAS = panels.BLOCK, panels.VIEWS, panels.EXTRAS
EPOCHS = 4


def panel(rt):
    d = rt['dataset']
    p = read(Path(rt['project']) / 'runs' / panels.RUNS[d] / 'panel.json')
    declared = dict(dataset=d, status='FIXED_BEFORE_PREDICTION', count=COUNTS[d], receiver=RECEIVERS[d],
                    seed=POLICY['seeds'][d], historic_exposure=True)
    if any(p.get(key) != value for key, value in declared.items()):
        raise ValueError('Expected the fixed primary risk receiver and physical panel')
    return p


def expected(d):
    coverage = source.registered.coverage
    sessions, per = coverage.SESSION_COUNTS[d], coverage.PER_SESSION[d]
    anchor = 'real_gain' if d == 'lora' else 'posterior'
    return dict(status='SOURCE_FROZEN', method='source_trained_observed_noise', dataset=d, source_anchor=anchor,
                parent=base.PARENT, parent_formal=base.FORMAL_PARENT, R02_R07_frozen=True,
                frozen_original_R17_stages=0 if d == 'lora' else 3,
                source_pairs_run=coverage.RUNS[d], source_sessions=sessions, source_per_session=per,
                source_U=sessions * per, source_views=2, fft_size=FFT_SIZE, hop=HOP, bands=BANDS,
                maximum_spectral_gain=MAX_GAIN, maximum_relative_input_edit=MAX_EDIT,
                seed=FIT_SEEDS[d], epochs=EPOCHS, fit_batch=BLOCK[d],
                initialization='fresh_observation_gain', source_tx_reads=0, source_v_reads=0, target_reads=0,
                target_statistics_reads=0, hard_pseudolabels=0, teacher_used_for_fit=False)


@torch.no_grad()
def prepare(model, waves, batch, dataset):
    cache = [[], [], []]
    for index, trio in enumerate(zip(*(w.split(batch) for w in waves), strict=True)):
        clean, left, right = (w.to(base.DEVICE) for w in trio)
        repeated = torch.cat((left, right, clean))
        values = model.training_statistics(repeated, clean.repeat(3, 1))
        for output, value in zip(cache, values, strict=True):
            output.append(value.unflatten(0, (3, len(clean))))
        # The undisturbed source input is protected even if R07 is an imperfect forward model.
        cache[1][-1][2].zero_()
        covered = min((index + 1) * batch, len(waves[0]))
        if index == 0 or covered % 960 == 0 or covered == len(waves[0]):
            print('OBSERVED_NOISE_SOURCE_STATS', dataset, covered, len(waves[0]), flush=True)
    return tuple(torch.cat(values, dim=1) for values in cache)


@torch.no_grad()
def check_anchor(original, model, sample, dataset):
    previous = model.clean_limit.detach().clone()
    model.clean_limit.fill_(100.)
    output, local, anchor, dose = model.recover(sample)
    _, expected_local, expected_posterior, _ = base.native_parts(original, sample, dataset)
    torch.testing.assert_close(output, anchor, atol=0, rtol=0)
    torch.testing.assert_close(dose, torch.zeros_like(dose), atol=0, rtol=0)
    torch.testing.assert_close(local, expected_local, rtol=3e-4, atol=1e-5)
    torch.testing.assert_close(anchor, expected_local if dataset == 'lora' else expected_posterior,
                               rtol=3e-4, atol=1e-5)
    model.clean_limit.copy_(previous)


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
        waves = tuple(w[::per][:3] for w in waves)
    batch = min(BLOCK[d], len(waves[0]))
    model = ObservedNoiseRecovery(original, proof['source_anchor']).to(base.DEVICE).eval()
    proof.update(cache_run.calibrate(model, waves, per, batch, smoke=smoke))
    if smoke:
        check_anchor(original, model, waves[1].to(base.DEVICE), d)
    source_stats = prepare(model, waves, batch, d)
    if not all(bool(values.isfinite().all()) for values in source_stats):
        raise FloatingPointError('Nonfinite legal source observation statistics')
    torch.cuda.synchronize()
    start = monotonic()
    generator = torch.Generator(device=base.DEVICE).manual_seed(FIT_SEEDS[d])
    optimizer = torch.optim.AdamW(model.gain.parameters(), lr=1e-3, weight_decay=1e-4)
    model.gain.train()
    history = []
    updates = 0
    for epoch in range(1 if smoke else EPOCHS):
        loss_total = torch.zeros((), device=base.DEVICE)
        for index in torch.randperm(len(waves[0]), generator=generator, device=base.DEVICE).split(batch):
            inputs = tuple(values.index_select(1, index) for values in source_stats)
            loss = observation_loss(model.gain, *inputs)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.gain.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            loss_total += loss.detach()
            updates += 1
        history.append(float(loss_total) / (updates // (epoch + 1)))
        print('OBSERVED_NOISE_SOURCE_FIT', d, epoch + 1, updates, history[-1], flush=True)
    model.eval()
    with torch.no_grad():
        output, local, anchor, dose = model.recover(waves[1][:2].to(base.DEVICE))
        if not all(bool(x.isfinite().all()) for x in (output, local, anchor, dose)) or bool((dose > MAX_EDIT + 1e-6).any()):
            raise ValueError('Expected finite native IQ and bounded observation suppression')
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', d, flush=True)
        return
    proof.update(parameters=sum(p.numel() for p in model.parameters()), trained_parameters=sum(p.numel() for p in model.gain.parameters()),
                 preparation_seconds=start-t0, fit_seconds=monotonic()-start, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 optimizer_updates=updates, source_observation_loss_per_epoch=history)
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write(root/'fit.json', proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+name, type=Path, required=True)
    pub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        d = args.dataset
        cache = source.registered.coverage.RUNS[d]
        base.publish(args.repo, args.output, args.context, args.ssh_config, d, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(panels.RUNS[d],),
                     additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt'))
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id'] != RUNS[d]:
        raise ValueError('Unexpected observation suppression run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[d], minimum_free_mib=MINIMUM_FREE_MIB[d])
    elif args.action == 'predict':
        adapt = partial(ObservedNoiseRecovery, anchor=expected(d)['source_anchor'])
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS, views=VIEWS,
                     adapt=adapt, routing=ROUTING, screen_anchor='posterior')
    else:
        fit(rt, smoke=args.action=='smoke')


if __name__ == '__main__':
    main()
