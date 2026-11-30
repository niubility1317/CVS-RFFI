"""Fit a solver-only spectral preconditioner and run a blind paired target screen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import importlib
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, WISIG_CACHE, WISIG_PARENT, as_complex
from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE, RUNS as PRIOR_SCREENS
from experiments.pamf_lora_main.dura_real_gain_multiview_source import SOURCE_SCENES, source_six_views
from experiments.pamf_lora_main.dura_real_gain_pcg import SpectralPreconditioner
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_restoration.models import complex_iq, pair

RUNS = {'lora': '20261130-phase1-lora-solver-pcg-s2026115113-r01',
        'wisig': '20261130-phase1-wisig-solver-pcg-s2026115121-r01'}
PREDICTION_RETRIES = {dataset: run.removesuffix('r01')+'r02' for dataset, run in RUNS.items()}
SEEDS = {'lora': 2026115113, 'wisig': 2026115121}
GPUS = {'lora': 5, 'wisig': 3}
MIN_FREE_MIB = {'lora': 8192, 'wisig': 4096}
RX = {'lora': 'b200_2', 'wisig': '14-7'}
WISIG_PANELS = (
    ('20261128-phase1-wisig-extrap-replicate-s2026113641-r01', 300),
    ('20261128-phase1-wisig-global-contrast-replicate-s2026113865-r01', 300),
    ('20261128-phase1-wisig-sample-risk-replicate-s2026113953-r01', 300),
    ('20261128-phase1-wisig-broad-groups-target-s2026114409-r01', 300),
    ('20261128-phase1-wisig-domain-robust-replicate-s2026114585-r01', 600),
)
VIEWS = ('clean', 'practical_low_urban')
STEPS = 800
COUNT = 1000


def setup(rt, *, evaluation=False):
    if rt['dataset'] == 'lora':
        from experiments.pamf_lora_main.dura_real_gain_pcg_lora import boot_lora

        joint, native, _, _, reader, source, indices, anchor, reference, modified = boot_lora(
            rt, load_reader=evaluation)
        return source, indices, anchor, reference, modified, (joint, native, reader)

    from experiments.pamf_lora_main.dura_real_gain_pcg_wisig import boot_wisig

    source, indices, original, modified = boot_wisig(rt)

    def reference(received):
        return complex_iq(original(pair(received)))

    return source, indices, reference, reference, modified, None


def source_batches(rt, source, allowed, extras, rng, generator, *, smoke, steps=STEPS):
    if rt['dataset'] == 'lora':
        native = extras[1]
        for _ in range(1 if smoke else steps):
            selected = rng.choice(allowed, 4, replace=False)
            clean, observed = native.source_pair(as_complex(source[selected]), generator)[:2]
            scale = packet_scale(observed)
            yield clean/scale, observed/scale, selected
        return

    project = Path(rt['project'])
    cache = project/'runs'/WISIG_CACHE/'cache/train'
    receivers = np.load(cache/'rx.npy', mmap_mode='r', allow_pickle=False)
    days = np.load(cache/'day.npy', mmap_mode='r', allow_pickle=False)
    if receivers.shape != (len(source),) or days.shape != (len(source),):
        raise ValueError('WiSig legal source domains differ')
    domains = [(rx, day) for rx in (1, 3, 4, 6, 8) for day in (1, 2, 3)]
    pools = np.stack([rng.choice(allowed[(receivers[allowed] == rx) & (days[allowed] == day)],
                                 1 if smoke else 80, replace=False) for rx, day in domains])
    flat = pools.reshape(-1)
    views = source_six_views(project, source, flat)
    for step in range(1 if smoke else steps):
        pos = np.arange(len(domains))*pools.shape[1] + rng.integers(pools.shape[1], size=len(domains))
        yield as_complex(source[flat[pos]]), as_complex(views[step % len(views)][pos]), flat[pos]


def fit(rt, *, smoke=False):
    numerical_policy()
    dataset = rt['dataset']
    seed = SEEDS[dataset]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=DEVICE).manual_seed(seed+1)
    source, allowed, anchor, reference, modified, extras = setup(rt)
    model = SpectralPreconditioner().to(DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=6e-5)
    used = set()
    start = monotonic()
    for step, (clean, received, selected) in enumerate(
            source_batches(rt, source, allowed, extras, rng, generator, smoke=smoke), 1):
        used.update(map(int, selected))
        recovered = modified(model, received)
        preserved = modified(model, clean)
        with torch.no_grad():
            clean_anchor = anchor(clean)
            if step == 1:
                torch.testing.assert_close(recovered, reference(received), rtol=1e-5, atol=1e-6)
        energy = clean.abs().square().mean(-1).clamp_min(1e-8)
        error = (recovered-clean).abs().square().mean(-1)/energy
        retention = (preserved-clean_anchor).abs().square().mean(-1)/energy
        loss = error.mean() + 2*retention.mean()
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite source objective')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if step == 1 and not bool(norm > 0):
            raise ValueError('Preconditioner must receive a nonzero gradient')
        optimizer.step()
        schedule.step()
        if step == 1 or step % 50 == 0:
            print('SOURCE_PCG', dataset, step, float(loss.detach()), float(norm), flush=True)
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', dataset, flush=True)
        return
    torch.cuda.synchronize()
    root = Path(rt['run_root'])
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, seed=seed, steps=STEPS,
                 source_U_pool=len(allowed), distinct_source_U=len(used), training_tx_reads=0,
                 source_V_reads=0, target_reads=0, training_F_reads=0, pseudo_labels=0,
                 parameters=sum(p.numel() for p in model.parameters()),
                 seconds=monotonic()-start, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write(root/'fit.json', proof)


def select_panel(rt):
    dataset = rt['dataset']
    runs = Path(rt['project'])/'runs'
    rng = np.random.default_rng(SEEDS[dataset]+2)
    if dataset == 'lora':
        previous = read(runs/PRIOR_SCREENS[dataset]/'panel.json')
        if previous['receiver'] != RX[dataset]:
            raise ValueError('Prior registered panel receiver differs')
        remaining = sorted(set(range(2000))-set(previous['blind_order_indices']))
        if len(remaining) != COUNT:
            raise ValueError('Expected the remaining LoRa physical packets')
        rows = dict(blind_order_indices=remaining, excluded_panel=PRIOR_SCREENS[dataset])
    else:
        pool = []
        for name, count in WISIG_PANELS:
            record = read(runs/name/'panel.json')
            if record['receiver'] != RX[dataset] or len(record['physical_ids']) != count:
                raise ValueError('Expected receiver-only registered panels')
            pool.extend(record['physical_ids'])
        if len(set(pool)) != 1800:
            raise ValueError('WiSig blind pool differs')
        chosen = rng.choice(sorted(pool), COUNT, replace=False).tolist()
        ordered = np.load(runs/REFERENCE/'physical_ids.npy', allow_pickle=False)
        lookup = {str(value): i for i, value in enumerate(ordered)}
        rows = dict(physical_ids=chosen, reference_indices=[lookup[x] for x in chosen],
                    source_panels=[name for name, _ in WISIG_PANELS])
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                count=COUNT, seed=SEEDS[dataset]+2, historic_exposure=True, **rows)


@torch.no_grad()
def predict(rt):
    numerical_policy()
    dataset = rt['dataset']
    root = Path(rt['run_root'])
    project = Path(rt['project'])
    panel = read(root/'panel.json')
    source_fit = Path(rt.get('source_fit_root', root))
    cp = torch.load(source_fit/'model.pt', weights_only=True, map_location=DEVICE)
    proof = read(source_fit/'fit.json')
    if cp['proof'] != proof or (proof['status'], proof['dataset'], proof['seed'], proof['steps'],
                                proof['target_reads']) != ('SOURCE_FROZEN', dataset, SEEDS[dataset], STEPS, 0):
        raise ValueError('Expected frozen registered source preconditioner')
    model = SpectralPreconditioner().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(cp['model'], strict=True)
    source, source_indices, _, reference, modified, extras = setup(rt, evaluation=True)
    output = {}
    if dataset == 'lora':
        from experiments.pamf_lora_main.w24_native_full import channel_job

        joint, _, reader = extras

        def decisions(recover, raw):
            y = as_complex(raw)
            scale = packet_scale(y)
            z = recover(y/scale)*scale
            iq = np.asarray(z.resolve_conj().contiguous().view(torch.float32).tolist(), dtype=np.float32)
            iq = iq.view(np.complex64)
            return np.asarray(joint.classify_aperture(reader, joint.received_aperture(iq, DEVICE)), dtype=np.int16)

        if decisions(partial(modified, model), source[source_indices[:2]]).shape != (2,):
            raise ValueError('Frozen LoRa checkpoint default-head source smoke failed')
        target = Path(rt['native_target_root'])
        joint.target_contract(target)
        raw = joint.native(target, RX['lora'], 2000)
        indices = np.asarray(panel['blind_order_indices'], dtype=np.int64)
        sys.path.insert(0, str(Path(rt['release_root']).resolve()))
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
            for view in VIEWS:
                signals = raw[indices] if view == 'clean' else np.stack(list(pool.map(
                    partial(channel_job, view, RX['lora']), ((int(i), raw[i]) for i in indices), chunksize=16)))
                add_predictions(output, view, signals, 8, decisions, reference, partial(modified, model))
    else:
        original = importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
        reader = original.tri.reader_factory(read(project/'releases'/
            '20261125-phase1-wisig-native-fir-source-m4-r01-release/runtime.json')).eval().requires_grad_(False)

        def decisions(recover, raw):
            return np.asarray(original.classify(reader, recover(as_complex(raw))).argmax(1).tolist(), dtype=np.int16)

        if decisions(partial(modified, model), source[source_indices[:2]]).shape != (2,):
            raise ValueError('Frozen WiSig checkpoint default-head source smoke failed')
        ref = project/'runs'/REFERENCE
        indices = np.asarray(panel['reference_indices'], dtype=np.int64)
        ids = np.load(ref/'physical_ids.npy', allow_pickle=False)
        if ids[indices].tolist() != panel['physical_ids']:
            raise ValueError('Frozen WiSig panel ordering differs')
        for view in VIEWS:
            signals = np.load(ref/(view+'.npy'), mmap_mode='r', allow_pickle=False)
            if signals.shape != (168000, 2, 256):
                raise ValueError('Invalid WiSig reference shape')
            add_predictions(output, view, signals[indices], 64, decisions, reference, partial(modified, model))
    classes = 10 if dataset == 'lora' else 6
    if any(x.shape != (COUNT,) or x.dtype != np.int16 or ((x < 0) | (x >= classes)).any() for x in output.values()):
        raise ValueError('Malformed candidate/control predictions')
    with (root/'screen.npz').open('xb') as stream:
        np.savez(stream, **output)
    write(root/'screen-frozen.json', dict(status='PREDICTIONS_FROZEN', dataset=dataset,
        receiver=RX[dataset], count=COUNT, views=list(VIEWS), target_truth_read=False, target_fitting=False))


def add_predictions(output, view, signals, batch, decisions, reference, candidate):
    for key, recovery in ((view, candidate), ('unit_'+view, reference)):
        output[key] = np.concatenate([decisions(recovery, signals[i:i+batch]) for i in range(0, COUNT, batch)])
    print('PREDICTED', view, len(output[view]), flush=True)


def dispatch(runtime):
    rt = read(runtime)
    dataset = rt['dataset']
    retry = rt['run_id'] == PREDICTION_RETRIES[dataset]
    if not retry and rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected PCG run')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        free = dict(tuple(int(x.strip()) for x in row.split(',')) for row in subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True).splitlines())
        gpu = GPUS[dataset]
        if free[gpu] < MIN_FREE_MIB[dataset]:
            raise RuntimeError('Insufficient memory for registered GPU')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        if retry:
            source_fit = Path(rt['project'])/'runs'/RUNS[dataset]
            if Path(rt['source_fit_root']) != source_fit or read(source_fit/'state.json')['status'] != 'FAILED':
                raise ValueError('Retry requires the original stopped run and its frozen fit')
        for action in ('predict',) if retry else ('smoke', 'fit', 'predict'):
            if action == 'predict':
                panel = read(source_fit/'panel.json') if retry else select_panel(rt)
                if (panel['status'], panel['receiver'], panel['seed'], panel['count']) != (
                        'FIXED_BEFORE_PREDICTION', RX[dataset], SEEDS[dataset]+2, COUNT):
                    raise ValueError('Expected the original fixed target panel')
                write(root/'panel.json', panel)
            with (root/(action+'.log')).open('x', encoding='utf-8') as log:
                proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, action, str(runtime)],
                                        env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                write(root/'state.json', dict(status=action.upper(), pid=proc.pid, gpu=gpu), exclusive=False)
                if proc.wait():
                    raise RuntimeError(f'{action} failed. Partial artifacts preserved.')
        write(root/'state.json', dict(status='PREDICTIONS_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config, dataset, prediction_only=False):
    from experiments.pamf_lora_main.publish import release, release_commit

    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    run = PREDICTION_RETRIES[dataset] if prediction_only else RUNS[dataset]
    target = releases/'20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    if dataset == 'lora':
        external = [runs/PRIOR_SCREENS[dataset], runs/LORA_ACTION, runs/LORA_GAIN, releases/f'{LORA_GAIN}-release', target]
    else:
        external = [runs/WISIG_PARENT, runs/WISIG_CACHE/'cache', runs/REFERENCE,
                    releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release']
        external.extend(runs/name for name, _ in WISIG_PANELS)
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              native_target_root=str(target), external_releases=list(map(str, external)))
    if prediction_only:
        rt['source_fit_root'] = str(runs/RUNS[dataset])
        rt['external_releases'].append(rt['source_fit_root'])
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+name, type=Path, required=True)
    pub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    pub.add_argument('--prediction-only', action='store_true')
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'publish':
        publish(**args)
    elif action == 'dispatch':
        dispatch(args['runtime'])
    elif action == 'predict':
        predict(read(args['runtime']))
    else:
        fit(read(args['runtime']), smoke=action == 'smoke')
