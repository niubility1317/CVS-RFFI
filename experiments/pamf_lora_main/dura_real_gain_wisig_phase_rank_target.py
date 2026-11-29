"""WiSig phase-preserving source-ranked gain on a fresh target panel."""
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
from experiments.pamf_lora_main.dura_real_gain_phase_rank import PhaseRankGain
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura, R69_RUN, R69_RELEASE
from experiments.pamf_lora_main.dura_real_gain_wisig_source_groups_target import PARENT, PREVIOUS_TARGET_SCREEN, setup
from experiments.pamf_restoration.models import pair, complex_iq

RUN = '20261128-phase1-wisig-phase-rank-target-s2026114641-r01'
SEED, RX, COUNT = 2026114641, '1-1', 600
VIEWS = ('clean', 'practical_low_urban')
MODES = ('direct', 'wisig_r17', 'dura_v1', 'real_gain', 'phase_rank')


def select(rt):
    project, root = Path(rt['project']), Path(rt['run_root'])
    reference = project / 'runs/20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'
    manifest = read(reference / 'manifest.json')
    if manifest['status'] != 'FORMAL_REFERENCE_READY' or manifest['count'] != 168000 or not manifest['original_IQ_bytes_reused']:
        raise ValueError('Expected original registered received observations')
    all_ids = np.load(reference / 'physical_ids.npy', allow_pickle=False)
    names = ('20261128-phase1-wisig-domain-robust-target-s2026114561-r01',
             '20261128-phase1-wisig-dura-anchor-target-s2026113209-r01',
             '20261128-phase1-wisig-dura-r07-fourstep-target-s2026113289-r01',
             '20261128-phase1-wisig-dura-r07-solve-target-s2026113281-r01',
             '20261128-phase1-wisig-pair-consistency-target-s2026113305-r01',
             '20261128-phase1-wisig-physical-distill-target-s2026113177-r01',
             '20261128-phase1-wisig-physical-gate-target-s2026113241-r01',
             '20261128-phase1-wisig-residual-contrast-target-s2026113265-r01')
    panels = [read(project/'runs'/name/'panel.json') for name in names]
    if any(panel['receiver'] != RX or len(panel['physical_ids']) != size
           for panel, size in zip(panels, (600, 300, 300, 300, 300, 300, 300, 300), strict=True)):
        raise ValueError('Expected eight exposed receiver panels')
    excluded = np.unique(np.concatenate([panel['physical_ids'] for panel in panels]))
    if len(excluded) != 2700:
        raise ValueError('Expected 2700 disjoint exposed receiver IDs')
    truth = read(project/'runs/20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json')
    eligible = np.asarray([str(value) for value in all_ids if truth[str(value)]['receiver'] == RX])
    if len(eligible) != 24000 or not set(excluded).issubset(set(eligible)):
        raise ValueError('Expected registered receiver and prior IDs')
    eligible = eligible[~np.isin(eligible, excluded)]
    ids = np.random.default_rng(SEED+2).choice(eligible, COUNT, replace=False).tolist()
    write(root/'panel.json',dict(status='FIXED_BEFORE_PREDICTION',receiver=RX,count=COUNT,
          seed=SEED+2,paired_halves_seed=SEED+3,physical_ids=ids,
          selection='blind receiver sample excluding eight prior goal panels; receiver field only',
          excluded_panels=list(names),receiver_metadata_from_mixed_truth_index=True,historic_formal_exposure=True))



@torch.no_grad()
def predict(rt):
    project, root = Path(rt['project']), Path(rt['run_root'])
    pipeline = load_dura(project)
    source, source_ids, r17, real_gain, _ = setup(rt)
    original = importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    config = read(project / 'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release/runtime.json')
    reader = original.tri.reader_factory(config).eval().requires_grad_(False)
    candidate_root = project / 'runs/20261128-phase1-wisig-phase-rank-s2026114633-r01'
    checkpoint = torch.load(candidate_root / 'gain.pt', map_location='cuda:0', weights_only=True)
    proof = read(candidate_root / 'fit.json')
    if (checkpoint['proof'] != proof or (proof['status'], proof['seed'], proof['updates']) !=
            ('SOURCE_FROZEN', 2026114633, 2000) or any(proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected fixed lawful source-only learned radial checkpoint')
    gain = PhaseRankGain().to('cuda:0').eval().requires_grad_(False)
    gain.load_state_dict(checkpoint['weights'], strict=True)

    def classify(z):
        return np.asarray(original.classify(reader, z).argmax(1).cpu().tolist(), dtype=np.int16)

    def decisions(batch):
        y = as_complex(batch)
        scale = packet_scale(y)
        physical = r17(y)[0]
        restored, = pipeline(pair(y))
        anchor = complex_iq(restored.clone())
        real = real_gain(y / scale) * scale
        return np.stack([classify(z) for z in (y, physical, anchor, real, gain(y, anchor, physical)[0])])

    if decisions(source[source_ids[:2]]).shape != (len(MODES), 2):
        raise ValueError('Real-checkpoint source U no-query smoke failed')
    reference = project / 'runs/20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'
    manifest = read(reference / 'manifest.json')
    if manifest['status'] != 'FORMAL_REFERENCE_READY' or manifest['count'] != 168000 or not manifest['original_IQ_bytes_reused']:
        raise ValueError('Expected original registered received observations')
    all_ids = np.load(reference / 'physical_ids.npy', allow_pickle=False)
    panel = read(root / 'panel.json')
    if (panel['status'], panel['receiver'], panel['count'], panel['paired_halves_seed']) != ('FIXED_BEFORE_PREDICTION', RX, COUNT, SEED+3):
        raise ValueError('Expected fixed target panel')
    lookup = {str(value): i for i, value in enumerate(all_ids)}
    selected = np.asarray([lookup[x] for x in panel['physical_ids']], dtype=np.int64)
    if len(selected) != COUNT or len(np.unique(selected)) != COUNT:
        raise ValueError('Target panel must have 600 unique IDs')
    outputs = {}
    for view in VIEWS:
        received = np.load(reference / (view + '.npy'), mmap_mode='r', allow_pickle=False)
        if received.shape != (len(all_ids), 2, 256):
            raise ValueError('Registered received observations differ')
        values = received[selected]
        outputs[view] = np.concatenate([decisions(values[i:i+48]) for i in range(0, COUNT, 48)], axis=1)
        print('WISIG_DOMAIN_ROBUST_TARGET_SCREEN', view, COUNT, flush=True)
    with (root / 'screen.npz').open('xb') as stream:
        np.savez(stream, ids=all_ids[selected], **outputs)
    write(root / 'screen-frozen.json', dict(status='PREDICTIONS_FROZEN', modes=list(MODES), views=list(VIEWS),
          count=COUNT, target_RX=RX, TX_truth_reads=0, target_signal_reads=2*COUNT, receiver_metadata_from_truth_index=True))


def score(rt):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent CPU scorer required')
    root, project = Path(rt['run_root']), Path(rt['project'])
    frozen = read(root / 'screen-frozen.json')
    if (frozen['status'], frozen['modes'], frozen['views'], frozen['count'], frozen['TX_truth_reads']) != (
            'PREDICTIONS_FROZEN', list(MODES), list(VIEWS), COUNT, 0):
        raise ValueError('Both views must freeze before source truth')
    with np.load(root / 'screen.npz', allow_pickle=False) as archive:
        ids = archive['ids'].copy()
        predictions = {view: archive[view].copy() for view in VIEWS}
    if len(ids) != COUNT or any(value.shape != (len(MODES), COUNT) for value in predictions.values()):
        raise ValueError('Incomplete source predictions')
    truth = read(project / 'runs/20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json')
    labels = np.asarray([truth[str(x)]['label'] for x in ids], dtype=np.int64)
    permutation = np.random.default_rng(SEED + 3).permutation(len(ids))
    hard, clean = predictions[VIEWS[-1]], predictions['clean']
    pairs = {name: paired(hard[-1], hard[i], labels, permutation, 2) for i, name in enumerate(MODES[:-1])}
    clean_net = {name: int(((clean[-1] == labels).astype(np.int16) - (clean[i] == labels).astype(np.int16)).sum())
                 for i, name in enumerate(MODES[:-1])}
    primary = ('dura_v1', 'real_gain')
    promote = all(pairs[name]['passes'] for name in primary) and min(clean_net[name] for name in primary) >= -4
    write(root / 'screen-score.json', dict(status='TARGET_SCREEN_SCORED', truth_last=True, count=len(ids),
          modes=list(MODES), correct={v: (x == labels).sum(1).tolist() for v, x in predictions.items()},
          low_urban_pairs=pairs, clean_net=clean_net, promote=promote,
          promotion_controls=list(primary), exploratory_controls=['direct', 'wisig_r17'],
          missing_controls=[], formal_acceptance_complete=False,
          exposure='Historical full benchmark and receiver exposed; these 600 packets exclude eight previous goal panels totaling 2700 IDs. Selector reads receiver field of mixed truth index only; TX truth after prediction freeze.'))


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
              external_releases=[str(runs / value) for value in (PARENT, PREVIOUS_TARGET_SCREEN, '20261128-phase1-wisig-domain-robust-target-s2026114561-r01', '20261128-phase1-wisig-dura-anchor-target-s2026113209-r01', '20261128-phase1-wisig-dura-r07-fourstep-target-s2026113289-r01', '20261128-phase1-wisig-dura-r07-solve-target-s2026113281-r01', '20261128-phase1-wisig-pair-consistency-target-s2026113305-r01', '20261128-phase1-wisig-physical-distill-target-s2026113177-r01', '20261128-phase1-wisig-physical-gate-target-s2026113241-r01', '20261128-phase1-wisig-residual-contrast-target-s2026113265-r01', '20261128-phase1-wisig-phase-rank-s2026114633-r01', WISIG_CACHE, WISIG_PACKET, WISIG_PARENT, R69_RUN)] +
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
