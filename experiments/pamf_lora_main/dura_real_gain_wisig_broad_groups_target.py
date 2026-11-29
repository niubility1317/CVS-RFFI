"""Frozen matched-carrier DURA prior gain: development screen."""

import argparse
import copy
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex, wisig_models, wisig_real_prior
from experiments.pamf_lora_main.dura_real_gain_fusion import RealSpectralGain
from experiments.pamf_lora_main.dura_real_gain_amplitude import R17AmplitudeGain
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix
from experiments.pamf_lora_main.dura_real_gain_global_scale import GlobalDuraScale
from experiments.pamf_lora_main.dura_real_gain_prior_action_solve import action_prior_dura
from experiments.pamf_lora_main.dura_real_gain_physical_gate import PhysicalPacketGate
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_unroll
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura, R69_RUN, R69_RELEASE
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map
from experiments.pamf_lora_main.dura_real_gain_wisig_joint import original_student
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import load_gain, packet_scale, paired


RUN = '20261128-phase1-wisig-broad-groups-target-s2026114409-r01'
MULTI_PARENT = '20261128-phase1-wisig-broad-groups-s2026114401-r01'
FREQUENCY_PARENT = '20261128-phase1-wisig-frequency-mix-s2026113465-r01'
EIGHTH_TARGET_SCREEN = '20261128-phase1-wisig-dura-r07-fourstep-target-s2026113289-r01'
PAIR_PARENT = '20261128-phase1-wisig-pair-consistency-s2026113297-r01'
SEVENTH_TARGET_SCREEN = '20261128-phase1-wisig-dura-r07-solve-target-s2026113281-r01'
SIXTH_TARGET_SCREEN = '20261128-phase1-wisig-residual-contrast-target-s2026113265-r01'
FIFTH_TARGET_SCREEN = '20261128-phase1-wisig-physical-gate-target-s2026113241-r01'
CONTRAST_PARENT = '20261128-phase1-wisig-residual-contrast-s2026113257-r01'
FOURTH_TARGET_SCREEN = '20261128-phase1-wisig-dura-anchor-target-s2026113209-r01'
GATE_PARENT = '20261128-phase1-wisig-physical-gate-s2026113225-r01'
THIRD_TARGET_SCREEN = '20261128-phase1-wisig-physical-distill-target-s2026113177-r01'
SECOND_TARGET_SCREEN = '20261128-phase1-wisig-dura-probe-target-s2026113153-r01'
PHYSICAL_PARENT = '20261128-phase1-wisig-dura-anchor-gain-s2026113201-r01'
PREVIOUS_TARGET_SCREEN = '20261128-phase1-wisig-r17-probe-target-s2026113137-r01'
DURA_MIX_SCREEN = '20261128-phase1-wisig-dura-probe-mix-s2026113121-r01'
MULTISCENE_SCREEN = '20261128-phase1-wisig-r07-multiscene-probe-s2026113105-r01'
CONTINUED_SCREEN = '20261128-phase1-wisig-r07-probe-continue-s2026113097-r01'
PROBE_PARENT = '20261128-phase1-wisig-r07-probe-action-s2026113073-r01'
PACKET2D_SCREEN = '20261128-phase1-wisig-r07-packet2d-s2026113065-r01'
PAIRED_SCREEN = '20261128-phase1-wisig-r07-paired-residual-s2026113049-r01'
ACTION_CACHE_RUN = '20261019-phase1-restoration-learned-action-source-s2026092701-r07'
CONTINUE_SCREEN = '20261128-phase1-wisig-r07-action-continue-s2026112945-r01'
COARSE_SCREEN = '20261128-phase1-wisig-r02-coarse-joint-s2026112953-r01'
CONTRAST_SCREEN = '20261128-phase1-wisig-r07-packet-contrast-s2026112969-r01'
GATE_SCREEN = '20261128-phase1-wisig-r17-packet-gate-s2026112985-r01'
CONSENSUS_SCREEN = '20261128-phase1-wisig-r17-consensus-s2026113009-r01'
GROUP_SCREEN = '20261128-phase1-wisig-r07-group-robust-s2026113025-r01'
STRONG_SCREEN = '20261128-phase1-wisig-r07-action-strong-s2026112937-r01'
ACTION_PARENT = '20261128-phase1-wisig-r07-action-joint-s2026112925-r01'
JOINT_SCREEN = '20261128-phase1-wisig-r17-internal-joint-s2026112917-r01'
INTERNAL_SCREEN = '20261128-phase1-wisig-r17-internal-gain-s2026112909-r01'
AMPLITUDE_SCREEN = '20261128-phase1-wisig-r17-amplitude-gain-s2026112905-r01'
URBAN_PARENT = '20261128-phase1-wisig-r17-urban-source-s2026112893-r01'
DOSE_SCREEN = '20261128-phase1-wisig-r17-gain-dose-s2026112901-r01'
PREVIOUS_SCREEN = '20261128-phase1-wisig-r17-full-source-s2026112889-r01'
PARENT = '20261128-phase1-dura-realgain-crossdata-s2026112845-r02'
SEED, STEPS, BATCH, RX = 2026114409, 3000, 14, '14-7'
VIEWS = ('clean', 'practical_low_urban')
MODES = ('direct', 'wisig_r17', 'dura_v1', 'real_gain', 'prior_fusion', 'urban_fusion', 'action_fusion', 'probe_fusion', 'anchor_fusion', 'gate_fusion', 'contrast_fusion', 'solve2_fusion', 'solve4_fusion', 'pair_fusion', 'frequency_parent', 'fusion')


def spectral_fusion(model, observed, prior):
    return prior + model(observed.unflatten(-1, (8, 32)), prior.unflatten(-1, (8, 32))).flatten(-2)


def setup(rt):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    numerical_policy()
    project = Path(rt['project'])
    source, ids, r17 = wisig_models(project, rt['frozen_sources'])
    prior = wisig_real_prior(project)
    control = load_gain(project / 'runs' / PARENT, 'wisig', real=True)
    old_fusion = load_gain(project / 'runs' / PARENT, 'wisig')

    def real_gain(y):
        observed, estimate, scale = prior(y)
        return ((estimate + control(observed, estimate)) * scale).flatten(-2)

    return source, ids, r17, real_gain, old_fusion


def select_fresh_rows(ids, rx, day, previous_ids):
    result = []
    for value in (1, 2, 3):
        eligible = np.flatnonzero((rx == RX) & (day == value) & ~np.isin(ids, previous_ids))
        if len(eligible) < 100:
            raise ValueError('Insufficient source V packets outside previous screens')
        result.extend(np.random.default_rng(SEED + value).choice(eligible, 100, replace=False).tolist())
    return np.asarray(sorted(result), dtype=np.int64)


def urban_training_indices(unlabeled, quantile, scenes):
    if quantile.shape != scenes.shape:
        raise ValueError('Source observation metadata shapes differ')
    return np.intersect1d(unlabeled, np.flatnonzero((quantile >= .15) & (scenes == 5)))


def configure_action(model):
    model.requires_grad_(False)
    model.frozen.estimator.requires_grad_(True)
    model.eval()
    return model


def select(rt):
    project, root = Path(rt['project']), Path(rt['run_root'])
    reference = project / 'runs/20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'
    manifest = read(reference / 'manifest.json')
    if manifest['status'] != 'FORMAL_REFERENCE_READY' or manifest['count'] != 168000 or not manifest['original_IQ_bytes_reused']:
        raise ValueError('Expected original registered received observations')
    all_ids = np.load(reference / 'physical_ids.npy', allow_pickle=False)
    previous_runs = ('20261128-phase1-wisig-extrap-replicate-s2026113641-r01',
                     '20261128-phase1-wisig-global-contrast-replicate-s2026113865-r01',
                     '20261128-phase1-wisig-sample-risk-replicate-s2026113953-r01')
    previous = [read(project/'runs'/name/'panel.json') for name in previous_runs]
    if any(p['receiver'] != RX or len(p['physical_ids']) != 300 or len(set(p['physical_ids'])) != 300
           for p in previous):
        raise ValueError('Expected three previous second-receiver panels')
    excluded = np.unique(np.concatenate([p['physical_ids'] for p in previous]))
    if len(excluded) != 900:
        raise ValueError('Expected 900 disjoint exposed receiver IDs')
    # Only receiver metadata is consulted before prediction; TX/day fields remain unused.
    truth = read(project/'runs/20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json')
    eligible = np.asarray([str(x) for x in all_ids if truth[str(x)]['receiver'] == RX])
    if len(eligible) != 24000 or not set(excluded).issubset(set(eligible)):
        raise ValueError('Expected registered receiver and prior IDs')
    eligible = eligible[~np.isin(eligible, excluded)]
    ids = np.random.default_rng(SEED+2).choice(eligible, 300, replace=False).tolist()
    write(root/'panel.json',dict(status='FIXED_BEFORE_PREDICTION',receiver=RX,count=300,
          seed=SEED+2,paired_halves_seed=SEED+3,physical_ids=ids,
          selection='blind sample from receiver excluding earlier goal panel; receiver field only',
          excluded_panels=list(previous_runs),receiver_metadata_from_mixed_truth_index=True,historic_formal_exposure=True))



@torch.no_grad()
def predict(rt):
    import importlib
    project, root = Path(rt['project']), Path(rt['run_root'])
    pipeline = load_dura(project)
    source, source_ids, r17, real_gain, old_fusion = setup(rt)
    from leo_practical.channel import normalize_input
    from experiments.pamf_reception_restore.data import shared_pair
    original = importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    reference = project / 'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release'
    config = read(reference / 'runtime.json')
    reader = original.tri.reader_factory(config).eval().requires_grad_(False)
    parent_root = project / 'runs' / URBAN_PARENT
    parent = torch.load(parent_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    parent_proof = read(parent_root / 'fit.json')
    if parent['proof'] != parent_proof or parent_proof['status'] != 'SOURCE_FROZEN' or any(
            parent_proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads')):
        raise ValueError('Expected source-only urban real-gain control')
    urban = RealSpectralGain(32).to(DEVICE).eval().requires_grad_(False)
    urban.load_state_dict(parent['weights'], strict=True)
    action_root = project / 'runs' / ACTION_PARENT
    action_parent = torch.load(action_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    action_proof = read(action_root / 'fit.json')
    if action_parent['proof'] != action_proof or action_proof['status'] != 'SOURCE_FROZEN' or any(
            action_proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads')):
        raise ValueError('Expected lawful source-only action fusion control')
    old_r17 = original_student(project).eval().requires_grad_(False)
    old_r17.frozen.estimator.load_state_dict(action_parent['estimator'], strict=True)
    old_gain = R17AmplitudeGain(32).to(DEVICE).eval().requires_grad_(False)
    old_gain.load_state_dict(action_parent['weights'], strict=True)
    probe_root = project / 'runs' / PROBE_PARENT
    probe_parent = torch.load(probe_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    probe_proof = read(probe_root / 'fit.json')
    if (probe_parent['proof'] != probe_proof or (probe_proof['status'], probe_proof['seed'], probe_proof['updates']) !=
            ('SOURCE_FROZEN', 2026113073, 1500) or any(probe_proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected lawful source-only probe parent')
    probe_r17 = original_student(project).eval().requires_grad_(False)
    probe_r17.frozen.estimator.load_state_dict(probe_parent['estimator'], strict=True)
    probe_gain = PacketR17Gain(32).to(DEVICE).eval().requires_grad_(False)
    probe_gain.load_state_dict(probe_parent['weights'], strict=True)
    physical_root = project / 'runs' / PHYSICAL_PARENT
    physical_parent = torch.load(physical_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    physical_proof = read(physical_root / 'fit.json')
    if (physical_parent['proof'] != physical_proof or
            (physical_proof['status'], physical_proof['seed'], physical_proof['updates']) !=
            ('SOURCE_FROZEN', 2026113201, 1500) or any(physical_proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected source-only physical-teacher model')
    physical_r17 = original_student(project).eval().requires_grad_(False)
    physical_gain = PacketR17Gain(32).to(DEVICE).eval().requires_grad_(False)
    physical_gain.load_state_dict(physical_parent['weights'], strict=True)
    gate_root = project / 'runs' / GATE_PARENT
    gate_parent = torch.load(gate_root / 'gate.pt', map_location=DEVICE, weights_only=True)
    gate_proof = read(gate_root / 'fit.json')
    if (gate_parent['proof'] != gate_proof or (gate_proof['status'], gate_proof['seed'], gate_proof['updates']) !=
            ('SOURCE_FROZEN', 2026113225, 1500) or any(gate_proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected source-only frozen physical gate')
    gate = PhysicalPacketGate().to(DEVICE).eval().requires_grad_(False)
    gate.load_state_dict(gate_parent['weights'], strict=True)
    contrast_root = project / 'runs' / CONTRAST_PARENT
    contrast_parent = torch.load(contrast_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    contrast_proof = read(contrast_root / 'fit.json')
    if (contrast_parent['proof'] != contrast_proof or (contrast_proof['status'], contrast_proof['seed'], contrast_proof['updates']) !=
            ('SOURCE_FROZEN', 2026113257, 1500) or any(contrast_proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected source-only residual contrast model')
    contrast_r17 = original_student(project).eval().requires_grad_(False)
    contrast_r17.frozen.estimator.load_state_dict(contrast_parent['estimator'], strict=True)
    contrast_gain = R17AmplitudeGain(32).to(DEVICE).eval().requires_grad_(False)
    contrast_gain.load_state_dict(contrast_parent['weights'], strict=True)
    pair_root = project / 'runs' / PAIR_PARENT
    pair_parent = torch.load(pair_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    pair_proof = read(pair_root / 'fit.json')
    if (pair_parent['proof'] != pair_proof or (pair_proof['status'], pair_proof['seed'], pair_proof['updates']) !=
            ('SOURCE_FROZEN', 2026113297, 1500) or any(pair_proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected source-only paired-residual model')
    pair_r17 = original_student(project).eval().requires_grad_(False)
    pair_r17.frozen.estimator.load_state_dict(pair_parent['estimator'], strict=True)
    pair_gain = PacketR17Gain(32).to(DEVICE).eval().requires_grad_(False)
    pair_gain.load_state_dict(pair_parent['weights'], strict=True)
    multi_root = project / 'runs' / MULTI_PARENT
    multi_parent = torch.load(multi_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    multi_proof = read(multi_root / 'fit.json')
    if (multi_parent['proof'] != multi_proof or (multi_proof['status'], multi_proof['seed'], multi_proof['updates']) !=
            ('SOURCE_FROZEN', 2026114401, 3000) or any(multi_proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected source-only fixed receiver-balanced candidate')
    multi_gain = GlobalDuraScale().to(DEVICE).eval().requires_grad_(False)
    multi_gain.load_state_dict(multi_parent['weights'], strict=True)
    candidate = copy.deepcopy(pipeline.pipeline.model).eval().requires_grad_(False)
    candidate.frozen.estimator.load_state_dict(multi_parent['estimator'], strict=True)
    candidate.prior.load_state_dict(multi_parent['prior'], strict=True)
    frequency_root = project / 'runs' / FREQUENCY_PARENT
    frequency_parent = torch.load(frequency_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    frequency_proof = read(frequency_root / 'fit.json')
    if (frequency_parent['proof'] != frequency_proof or (frequency_proof['status'], frequency_proof['seed'], frequency_proof['updates']) !=
            ('SOURCE_FROZEN', 2026113465, 1500) or any(frequency_proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected source-only frozen frequency parent')
    frequency_gain = FrequencyMix().to(DEVICE).eval().requires_grad_(False)
    frequency_gain.load_state_dict(frequency_parent['weights'], strict=True)

    def classify(z):
        return np.asarray(original.classify(reader, z).argmax(1).cpu().tolist(), dtype=np.int16)

    def decisions(batch):
        y = as_complex(batch)
        scale = packet_scale(y)
        n = y / scale
        p, action = r17(n)
        r = real_gain(n)
        dura, = pipeline(pair(y))
        dura = dura.clone()
        normalized_dura, = pipeline(pair(n))
        _, physical_action, physical_variance = physical_r17.frozen.estimate(pair(n))
        anchor_output = physical_gain(n, complex_iq(normalized_dura), p, physical_action)
        gated_output, _ = gate(n, anchor_output, p, physical_action)
        solved_output = weighted_map(physical_action, n, anchor_output, physical_variance, steps=2)
        solved_four_output = weighted_map(physical_action, n, anchor_output, physical_variance, steps=4)
        return np.stack([classify(z) for z in (y, r17(y)[0], complex_iq(dura), r * scale,
                         old_fusion(n, p, action) * scale, spectral_fusion(urban, n, p) * scale,
                         fused_unroll(old_r17, old_gain, n, r) * scale,
                         fused_unroll(probe_r17, probe_gain, n, r) * scale,
                         anchor_output * scale, gated_output * scale, fused_unroll(contrast_r17, contrast_gain, n, r) * scale, solved_output * scale, solved_four_output * scale, fused_unroll(pair_r17, pair_gain, n, r) * scale, frequency_gain(n, complex_iq(normalized_dura), p)[0] * scale, action_prior_dura(candidate, multi_gain, n, p)[0] * scale)])

    if decisions(source[source_ids[:2]]).shape != (len(MODES), 2):
        raise ValueError('No-query frozen checkpoint smoke failed')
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
        print('WISIG_TARGET_SCREEN', view, 300, flush=True)
    with (root / 'screen.npz').open('xb') as stream:
        np.savez(stream, ids=all_ids[selected], **outputs)
    write(root / 'screen-frozen.json', dict(status='PREDICTIONS_FROZEN', modes=list(MODES), views=list(VIEWS),
          count=len(selected), target_RX=RX, TX_truth_reads=0, target_signal_reads=600, receiver_metadata_from_truth_index=True))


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
          promotion_controls=list(primary), exploratory_controls=list(MODES[4:-1]),
          missing_controls=[], formal_acceptance_complete=False,
          exposure='Historical full benchmark and receiver exposed; this panel excludes 900 prior goal IDs. Selector reads receiver field only from mixed truth index before prediction; TX labels scored after freeze.'))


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
              external_releases=[str(runs / FREQUENCY_PARENT), str(runs / PARENT), str(runs / PREVIOUS_SCREEN), str(runs / URBAN_PARENT), str(runs / DOSE_SCREEN), str(runs / AMPLITUDE_SCREEN), str(runs / INTERNAL_SCREEN), str(runs / JOINT_SCREEN), str(runs / ACTION_PARENT), str(runs / STRONG_SCREEN), str(runs / CONTINUE_SCREEN), str(runs / COARSE_SCREEN), str(runs / CONTRAST_SCREEN), str(runs / GATE_SCREEN), str(runs / CONSENSUS_SCREEN), str(runs / GROUP_SCREEN), str(runs / PAIRED_SCREEN), str(runs / PACKET2D_SCREEN), str(runs / PROBE_PARENT), str(runs / CONTINUED_SCREEN), str(runs / MULTISCENE_SCREEN), str(runs / DURA_MIX_SCREEN), str(runs / PREVIOUS_TARGET_SCREEN), str(runs / SECOND_TARGET_SCREEN), str(runs / THIRD_TARGET_SCREEN), str(runs / FOURTH_TARGET_SCREEN), str(runs / FIFTH_TARGET_SCREEN), str(runs / SIXTH_TARGET_SCREEN), str(runs / SEVENTH_TARGET_SCREEN), str(runs / EIGHTH_TARGET_SCREEN), str(runs / MULTI_PARENT), str(runs / '20261128-phase1-wisig-extrap-replicate-s2026113641-r01'), str(runs / '20261128-phase1-wisig-global-contrast-replicate-s2026113865-r01'), str(runs / '20261128-phase1-wisig-sample-risk-replicate-s2026113953-r01'), str(runs / PAIR_PARENT), str(runs / CONTRAST_PARENT), str(runs / PHYSICAL_PARENT), str(runs / GATE_PARENT), str(runs / '20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'), str(runs / '20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json'), str(runs / ACTION_CACHE_RUN), str(runs / R69_RUN), str(releases / R69_RELEASE),
                 str(releases / '20261125-phase1-wisig-native-fir-source-m4-r01-release')])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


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
        dispatch(**args)
    else:
        {'select': select, 'predict': predict, 'score': score}[action](read(args['runtime']))
