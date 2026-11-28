"""Source-trained three-branch LoRa gate: exposed development screen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
import zipfile

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_lora_probe_action as base
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, as_complex
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_learned_gate import LearnedPacketGate, gate_features
from experiments.pamf_lora_main.dura_real_gain_spectral_route import SpectralRouteGate, spectral_route_features
from experiments.pamf_lora_main.dura_real_gain_global_scale import GlobalDuraScale
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale, paired
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_anchor_unroll
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.data import TARGET, label_ids, packet_indices, recording

RUN = '20261128-phase1-lora-spectral-route-guard-s2026114225-r01'
PARENT = '20261128-phase1-lora-spectral-route-s2026114177-r01'
SCALE_PARENT = '20261128-phase1-lora-scale-guided-s2026113905-r01'
SMALL_GATE = '20261128-phase1-lora-learned-gate-s2026113601-r01'
PRIOR_PARENT = '20261128-phase1-lora-r07-hard-margin-s2026113337-r01'
THIRD_TARGET = '20261128-phase1-lora-physical-distill-target-s2026113193-r01'
FOURTH_TARGET = '20261128-phase1-lora-physical-gate-target-s2026113249-r01'
SECOND_TARGET = '20261128-phase1-lora-r07-contrast-target-s2026113161-r01'
PREVIOUS_TARGET = '20261128-phase1-lora-r07-probe-target-s2026113145-r02'
RX, SEED, COUNT = 'n210_1', 2026114225, 300
VIEWS = ('clean', 'practical_low_urban')
MODES = ('direct', 'lora_native_r17', 'real_gain', 'adapted_r69', 'parent_fusion', 'small_gate', 'scale_fusion', 'joint_fusion')


@torch.no_grad()
def predict(rt):
    joint, native, old, contract, reader, _, baseline, r17 = base.boot(rt)
    from experiments.pamf_lora_main.w24_residual_pilot import r69_baseline, restore_r69
    from experiments.pamf_lora_main.w24_native_full import channel_job
    project, root, source = Path(rt['project']), Path(rt['run_root']), Path(old['source_root'])
    gate_root = project / 'runs' / PARENT
    checkpoint = torch.load(gate_root / 'gate.pt', map_location=DEVICE, weights_only=True)
    proof = read(gate_root / 'fit.json')
    if (checkpoint['proof'] != proof or (proof['status'], proof['seed'], proof['updates']) !=
            ('SOURCE_FROZEN', 2026114177, 1500) or not proof['F_frozen'] or
            any(proof[k] for k in ('U_truth_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected lawful source-only LoRa learned gate')
    gate = SpectralRouteGate().to(DEVICE).eval().requires_grad_(False)
    gate.load_state_dict(checkpoint['weights'], strict=True)
    small_root = project / 'runs' / SMALL_GATE
    small_checkpoint = torch.load(small_root / 'gate.pt', map_location=DEVICE, weights_only=True)
    small_proof = read(small_root / 'fit.json')
    if (small_checkpoint['proof'] != small_proof or (small_proof['status'], small_proof['seed'], small_proof['updates']) !=
            ('SOURCE_FROZEN', 2026113601, 1500) or not small_proof['F_frozen'] or
            any(small_proof[k] for k in ('U_truth_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected lawful source-only small-pool LoRa gate')
    small_gate = LearnedPacketGate().to(DEVICE).eval().requires_grad_(False)
    small_gate.load_state_dict(small_checkpoint['weights'], strict=True)
    prior_root = project / 'runs' / PRIOR_PARENT
    prior_checkpoint = torch.load(prior_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    prior_proof = read(prior_root / 'fit.json')
    if (prior_checkpoint['proof'] != prior_proof or (prior_proof['status'], prior_proof['seed'], prior_proof['updates']) !=
            ('SOURCE_FROZEN', 2026113337, 1500) or not prior_proof['F_frozen'] or
            any(prior_proof[k] for k in ('U_truth_reads','V_reads','target_reads'))):
        raise ValueError('Expected lawful source-only LoRa prior candidate')
    prior_gain = PacketR17Gain(1024).to(DEVICE).eval().requires_grad_(False)
    prior_gain.load_state_dict(prior_checkpoint['weights'], strict=True)
    prior_r17 = native.dura_model(project / 'runs' / LORA_ACTION, contract, DEVICE).eval().requires_grad_(False)
    prior_r17.estimator.load_state_dict(prior_checkpoint['estimator'], strict=True)
    scale_root = project / 'runs' / SCALE_PARENT
    scale_checkpoint = torch.load(scale_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    scale_proof = read(scale_root / 'fit.json')
    if (scale_checkpoint['proof'] != scale_proof or (scale_proof['status'],scale_proof['seed'],scale_proof['updates']) !=
            ('SOURCE_FROZEN',2026113905,1500) or not scale_proof['F_frozen'] or
            any(scale_proof[k] for k in ('U_truth_reads','V_reads','target_reads'))):
        raise ValueError('Expected lawful source-only LoRa scale parent')
    scale_gain = GlobalDuraScale().to(DEVICE).eval().requires_grad_(False)
    scale_gain.load_state_dict(scale_checkpoint['weights'], strict=True)
    r69 = r69_baseline(dict(rt, source_root=str(source)), contract, DEVICE)

    def logits(z):
        cpu = np.asarray(z.contiguous().view(torch.float32).tolist(), dtype=np.float32).view(np.complex64)
        values = reader(joint.received_aperture(cpu, DEVICE))[0]
        if values.ndim != 2 or len(values) != len(z) or not torch.isfinite(values).all():
            raise ValueError('Expected finite frozen default-head logits')
        return values

    def classify(z):
        return np.asarray(logits(z).argmax(-1).cpu().tolist(), dtype=np.int16)

    def decisions(raw):
        y = as_complex(raw)
        scale = packet_scale(y)
        normalized = y / scale
        p, _ = baseline(normalized)
        restored, _ = restore_r69(raw, *r69, DEVICE)
        base_output = baseline(y)[0]
        parent_output = fused_anchor_unroll(prior_r17, prior_gain, normalized, p) * scale
        scaled_output = scale_gain(normalized, base_output/scale, parent_output/scale)[0] * scale
        base_logits, parent_logits, scale_logits = logits(base_output), logits(parent_output), logits(scaled_output)
        features = gate_features(base_logits, parent_logits, base_output, parent_output)
        small_selected = torch.where((small_gate(features) > 0)[:, None], parent_output, base_output)
        direct_logits = logits(y)
        choice = gate(spectral_route_features((direct_logits,base_logits,parent_logits),(y,base_output,parent_output))).argmax(-1)
        selected = torch.stack((y,base_output,parent_output),dim=1)[torch.arange(len(y),device=DEVICE),choice]
        values = (y, r17(y), base_output, as_complex(restored), parent_output, small_selected, scaled_output, selected)
        return np.stack([classify(z) for z in values])

    if decisions(joint.source_role(source, contract, 'U_s')[0][:2]).shape != (len(MODES), 2):
        raise ValueError('Real-checkpoint source U no-query smoke failed')
    target = Path(rt['native_target_root'])
    joint.target_contract(target)
    prior_runs = ('20261128-phase1-lora-listwise-gate-replicate-s2026114065-r01',
                  '20261128-phase1-lora-clean-listwise-guard-s2026114113-r01',
                  '20261128-phase1-lora-class-balanced-guard-s2026114169-r01')
    panels = [read(project / 'runs' / run / 'panel.json') for run in prior_runs]
    if any(panel['receiver'] != RX or len(panel['blind_order_indices']) != 300 for panel in panels):
        raise ValueError('Expected prior n210_1 exposed panels')
    exposed = np.unique(np.concatenate([panel['blind_order_indices'] for panel in panels]))
    if len(exposed) != 900:
        raise ValueError('Expected 900 disjoint exposed n210_1 IDs')
    eligible = np.setdiff1d(np.arange(2000), exposed)
    indices = np.random.default_rng(SEED).choice(eligible, COUNT, replace=False)
    write(root / 'panel.json', dict(status='FIXED_BEFORE_PREDICTION', receiver=RX, count=COUNT, seed=SEED, paired_halves_seed=SEED+3, blind_order_indices=indices.tolist(), selection='uniform excluding s4065, s4113 and s4169 exposed IDs', historic_formal_exposure=True))
    raw = joint.native(target, RX, 2000)
    matrix = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for view in VIEWS:
            values = raw[indices] if view == 'clean' else np.stack(list(pool.map(
                partial(channel_job, view, RX), ((int(i), raw[i]) for i in indices), chunksize=8)))
            matrix[view] = np.concatenate([decisions(values[i:i+8]) for i in range(0, COUNT, 8)], axis=1)
            print('LORA_TARGET_SCREEN', RX, view, COUNT, flush=True)
    with (root / 'screen.npz').open('xb') as stream:
        np.savez(stream, indices=indices, **matrix)
    write(root / 'screen-frozen.json', dict(status='PREDICTIONS_FROZEN', modes=list(MODES),
          views=list(VIEWS), count=COUNT, target_RX=RX, target_truth_read=False,
          observation='registered 8192-point Full', historic_formal_exposure=True))


def score_local(predictions, dataset, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent CPU truth-side scorer required')
    root = Path(predictions)
    frozen = read(root / 'screen-frozen.json')
    if (frozen['status'], frozen['modes'], frozen['views'], frozen['count'], frozen['target_truth_read']) != (
            'PREDICTIONS_FROZEN', list(MODES), list(VIEWS), COUNT, False):
        raise ValueError('All target rows and views must freeze before truth')
    panel = read(root / 'panel.json')
    with np.load(root / 'screen.npz', allow_pickle=False) as data:
        indices = data['indices'].copy()
        outputs = {view: data[view].copy() for view in VIEWS}
    if (indices.tolist() != panel['blind_order_indices'] or len(np.unique(indices)) != COUNT or
            any(value.shape != (len(MODES), COUNT) for value in outputs.values())):
        raise ValueError('Incomplete or mismatched target predictions')
    with zipfile.ZipFile(Path(dataset) / 'multiple_receiver_test.zip') as archive:
        with recording(archive, f'{RX}_test.h5', Path(output).parent) as capture:
            labels = label_ids(capture, 2000)[packet_indices(2000, TARGET.index(RX))][indices]
    permutation = np.random.default_rng(SEED + 3).permutation(COUNT)
    pairs = {name: paired(outputs[VIEWS[-1]][-1], outputs[VIEWS[-1]][i], labels, permutation, 2)
             for i, name in enumerate(MODES[:-1])}
    clean_net = {name: int(((outputs['clean'][-1] == labels).astype(np.int16) -
                           (outputs['clean'][i] == labels).astype(np.int16)).sum())
                 for i, name in enumerate(MODES[:-1])}
    primary = ('direct', 'lora_native_r17', 'real_gain', 'adapted_r69')
    promote = all(pairs[name]['passes'] for name in primary) and min(clean_net[name] for name in primary) >= -2
    write(Path(output), dict(status='TARGET_SCREEN_SCORED', truth_last=True, count=COUNT,
          modes=list(MODES), correct={v: (x == labels).sum(1).tolist() for v, x in outputs.items()},
          low_urban_pairs=pairs, clean_net=clean_net, promote=promote, promotion_controls=list(primary),
          exploratory_controls=['parent_fusion', 'small_gate', 'scale_fusion'], formal_acceptance_complete=False,
          r69_identity='LoRa source-trained R69 architecture with historical gate and half-dose; not WiSig DURA v1',
          exposure='Historic full benchmark exposed; this n210_1 panel excludes 900 previously goal-exposed physical IDs and is a targeted clean guard.'))


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        available = free_gpus()
        gpu = next(g for g in (5, 7, 2, 3, 6, 1, 4, 0) if g in available)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        with (root / 'predict.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write(root / 'state.json', dict(status='PREDICT', pid=proc.pid, gpu=gpu), exclusive=False)
        if proc.wait():
            raise RuntimeError('Prediction failed; preserve partial artifacts')
        write(root / 'state.json', dict(status='PREDICTIONS_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.w24_residual_pilot import R69_TRAIN, R69_GATE
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN), native_target_root=str(target),
              external_releases=[str(runs / value) for value in (PARENT, SMALL_GATE, PRIOR_PARENT, SCALE_PARENT, '20261128-phase1-lora-listwise-gate-replicate-s2026114065-r01', '20261128-phase1-lora-clean-listwise-guard-s2026114113-r01', '20261128-phase1-lora-class-balanced-guard-s2026114169-r01', PREVIOUS_TARGET, SECOND_TARGET, THIRD_TARGET, FOURTH_TARGET, LORA_ACTION, base.LORA_GAIN, R69_TRAIN, R69_GATE)] +
              [str(target)] + [str(releases / f'{value}-release') for value in (base.LORA_GAIN, R69_TRAIN, R69_GATE)])
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'predict'):
        commands.add_parser(action).add_argument('runtime', type=Path)
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + field, type=Path, required=True)
    score = commands.add_parser('score-local')
    for field in ('predictions', 'dataset', 'output'):
        score.add_argument('--' + field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'publish':
        publish(**args)
    elif action == 'score-local':
        score_local(**args)
    elif action == 'dispatch':
        dispatch(args['runtime'])
    else:
        predict(read(args['runtime']))
