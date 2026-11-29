"""WiSig DURA-phase-preserving physical radial projection target screen."""
import argparse
import importlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex, WISIG_CACHE, WISIG_PACKET, WISIG_PARENT
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale, paired
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura, R69_RUN, R69_RELEASE
from experiments.pamf_lora_main.dura_real_gain_wisig_source_groups_target import PARENT, PREVIOUS_TARGET_SCREEN, setup
from experiments.pamf_restoration.models import pair, complex_iq

RUN = '20261128-phase1-wisig-radial-projection-target-s2026114449-r01'
SEED, RX = 2026114449, '1-1'
VIEWS = ('clean', 'practical_low_urban')
MODES = ('direct', 'wisig_r17', 'dura_v1', 'real_gain', 'radial_projection')


def radial_projection(anchor, physical):
    if anchor.shape != physical.shape or anchor.ndim != 2 or anchor.shape[-1] != 256:
        raise ValueError('Expected matching 256-point complex packets')
    a = torch.fft.fft(anchor.reshape(-1, 8, 32), dim=-1)
    p = torch.fft.fft(physical.reshape(-1, 8, 32), dim=-1)
    power = a.abs().square()
    ratio = ((p * a.conj()).real / (power + 1e-12)).clamp(0., 2.)
    return torch.fft.ifft(a * (1. + .25 * (ratio - 1.)), dim=-1).reshape_as(anchor)


def select(rt):
    project, root = Path(rt['project']), Path(rt['run_root'])
    reference = project / 'runs/20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'
    manifest = read(reference / 'manifest.json')
    if manifest['status'] != 'FORMAL_REFERENCE_READY' or manifest['count'] != 168000 or not manifest['original_IQ_bytes_reused']:
        raise ValueError('Expected original registered received observations')
    all_ids = np.load(reference / 'physical_ids.npy', allow_pickle=False)
    previous = read(project/'runs'/PREVIOUS_TARGET_SCREEN/'panel.json')
    ids = previous['physical_ids']
    if previous['receiver'] != RX or len(ids) != 300 or len(set(ids)) != 300:
        raise ValueError('Expected 300 fixed previously exposed receiver IDs')
    write(root/'panel.json',dict(status='FIXED_BEFORE_PREDICTION',receiver=RX,count=300,
          seed=previous['seed'],paired_halves_seed=SEED+3,physical_ids=ids,
          selection='reuse previously exposed fixed development panel; no target truth read',
          reused_development_panel=PREVIOUS_TARGET_SCREEN,historic_formal_exposure=True))



@torch.no_grad()
def predict(rt):
    project, root = Path(rt['project']), Path(rt['run_root'])
    pipeline = load_dura(project)
    source, source_ids, r17, real_gain, _ = setup(rt)
    original = importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    config = read(project / 'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release/runtime.json')
    reader = original.tri.reader_factory(config).eval().requires_grad_(False)

    def classify(z):
        return np.asarray(original.classify(reader, z).argmax(1).cpu().tolist(), dtype=np.int16)

    def decisions(batch):
        y = as_complex(batch)
        scale = packet_scale(y)
        physical = r17(y)[0]
        restored, = pipeline(pair(y))
        anchor = complex_iq(restored.clone())
        real = real_gain(y / scale) * scale
        return np.stack([classify(z) for z in (y, physical, anchor, real, radial_projection(anchor, physical))])

    if decisions(source[source_ids[:2]]).shape != (len(MODES), 2):
        raise ValueError('Real-checkpoint source U no-query smoke failed')
    reference = project / 'runs/20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'
    manifest = read(reference / 'manifest.json')
    if manifest['status'] != 'FORMAL_REFERENCE_READY' or manifest['count'] != 168000 or not manifest['original_IQ_bytes_reused']:
        raise ValueError('Expected original registered received observations')
    all_ids = np.load(reference / 'physical_ids.npy', allow_pickle=False)
    panel = read(root / 'panel.json')
    if (panel['status'], panel['receiver'], panel['count'], panel['paired_halves_seed']) != ('FIXED_BEFORE_PREDICTION', RX, 300, SEED+3):
        raise ValueError('Expected fixed target panel')
    lookup = {str(value): i for i, value in enumerate(all_ids)}
    selected = np.asarray([lookup[x] for x in panel['physical_ids']], dtype=np.int64)
    if len(selected) != 300 or len(np.unique(selected)) != 300:
        raise ValueError('Target panel must have 300 unique IDs')
    outputs = {}
    for view in VIEWS:
        received = np.load(reference / (view + '.npy'), mmap_mode='r', allow_pickle=False)
        if received.shape != (len(all_ids), 2, 256):
            raise ValueError('Registered received observations differ')
        values = received[selected]
        outputs[view] = np.concatenate([decisions(values[i:i+48]) for i in range(0, 300, 48)], axis=1)
        print('WISIG_RADIAL_TARGET_SCREEN', view, 300, flush=True)
    with (root / 'screen.npz').open('xb') as stream:
        np.savez(stream, ids=all_ids[selected], **outputs)
    write(root / 'screen-frozen.json', dict(status='PREDICTIONS_FROZEN', modes=list(MODES), views=list(VIEWS),
          count=300, target_RX=RX, TX_truth_reads=0, target_signal_reads=600, receiver_metadata_from_truth_index=False))


def score(rt):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent CPU scorer required')
    root, project = Path(rt['run_root']), Path(rt['project'])
    frozen = read(root / 'screen-frozen.json')
    if (frozen['status'], frozen['modes'], frozen['views'], frozen['count'], frozen['TX_truth_reads']) != (
            'PREDICTIONS_FROZEN', list(MODES), list(VIEWS), 300, 0):
        raise ValueError('Both views must freeze before source truth')
    with np.load(root / 'screen.npz', allow_pickle=False) as archive:
        ids = archive['ids'].copy()
        predictions = {view: archive[view].copy() for view in VIEWS}
    if len(ids) != 300 or any(value.shape != (len(MODES), 300) for value in predictions.values()):
        raise ValueError('Incomplete source predictions')
    truth = read(project / 'runs/20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json')
    labels = np.asarray([truth[str(x)]['label'] for x in ids], dtype=np.int64)
    permutation = np.random.default_rng(SEED + 3).permutation(len(ids))
    hard, clean = predictions[VIEWS[-1]], predictions['clean']
    pairs = {name: paired(hard[-1], hard[i], labels, permutation, 2) for i, name in enumerate(MODES[:-1])}
    clean_net = {name: int(((clean[-1] == labels).astype(np.int16) - (clean[i] == labels).astype(np.int16)).sum())
                 for i, name in enumerate(MODES[:-1])}
    primary = ('direct', 'wisig_r17', 'dura_v1', 'real_gain')
    promote = all(pairs[name]['passes'] for name in primary) and min(clean_net[name] for name in primary) >= -2
    write(root / 'screen-score.json', dict(status='TARGET_SCREEN_SCORED', truth_last=True, count=len(ids),
          modes=list(MODES), correct={v: (x == labels).sum(1).tolist() for v, x in predictions.items()},
          low_urban_pairs=pairs, clean_net=clean_net, promote=promote,
          promotion_controls=list(primary), exploratory_controls=[],
          missing_controls=[], formal_acceptance_complete=False,
          exposure='Historical benchmark and this development panel exposed; no target-fitted projection strength or threshold.'))


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    state = root / 'state.json'
    try:
        available = free_gpus()
        if not available:
            raise RuntimeError('No GPU with 8 GiB available')
        gpu = next(value for value in (7, 2, 3, 6, 1, 4, 0, 5) if value in available)
        for action in ('select', 'predict', 'score'):
            device = gpu if action == 'predict' else None
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device is None else str(device),
                       OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
            args = [sys.executable, '-u', '-m', __spec__.name, action, str(runtime)]
            with (root / f'{action}.log').open('x', encoding='utf-8') as log:
                proc = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(state, dict(status=action.upper(), pid=proc.pid, gpu=device), exclusive=False)
            print('WISIG_R17_PROBE_MIX_WORKER', action, proc.pid, device, flush=True)
            if proc.wait():
                raise RuntimeError(f'{action} failed; preserve partial artifacts')
        write(state, dict(status='TARGET_SCREEN_SCORED', gpu=gpu, promote=read(root / 'screen-score.json')['promote']),
              exclusive=False)
    except Exception as error:
        write(state, dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN),
              external_releases=[str(runs / value) for value in (PARENT, PREVIOUS_TARGET_SCREEN, WISIG_CACHE, WISIG_PACKET, WISIG_PARENT, R69_RUN)] +
              [str(runs / '20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'),
               str(runs / '20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json'),
               str(releases / R69_RELEASE), str(releases / '20261125-phase1-wisig-native-fir-source-m4-r01-release')])
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'select', 'predict', 'score'):
        commands.add_parser(action).add_argument('runtime', type=Path)
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'publish':
        publish(**args)
    elif action == 'dispatch':
        dispatch(args['runtime'])
    else:
        globals()[action](read(args['runtime']))
