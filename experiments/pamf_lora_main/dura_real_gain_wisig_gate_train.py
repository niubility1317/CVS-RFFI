"""Fit packet-only physical mixing of frozen DURA gain and R17 on source U."""

import argparse
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_physical_gate import PhysicalPacketGate
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura, R69_RUN, R69_RELEASE
from experiments.pamf_lora_main.dura_real_gain_wisig_joint import original_student
from experiments.pamf_lora_main import dura_real_gain_wisig_physical_distill as base
from experiments.pamf_restoration.models import complex_iq, pair

RUN = '20261128-phase1-wisig-physical-gate-s2026113225-r01'
ANCHOR_PARENT = '20261128-phase1-wisig-dura-anchor-gain-s2026113201-r01'
SEED, STEPS, BATCH = 2026113225, 1500, 16


def fit(rt):
    project = Path(rt['project'])
    dura = load_dura(project)
    source, allowed, r17, _, _ = base.setup(rt)
    action_model = original_student(project).eval().requires_grad_(False)
    cache = project / 'runs' / base.ACTION_CACHE_RUN / 'cache/epochs/01'
    received = np.load(cache / 'received.npy', mmap_mode='r', allow_pickle=False)
    with np.load(cache / 'groups.npz', allow_pickle=False) as archive:
        scenes = archive['scene'].copy()
    if received.shape != source.shape or scenes.shape != (len(source),):
        raise ValueError('Source action cache does not match source U order')
    active = np.intersect1d(allowed, np.flatnonzero(scenes == 'practical_low_urban'))
    if not len(active):
        raise ValueError('No lawful source U low-urban observations')
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    anchor_root = project / 'runs' / ANCHOR_PARENT
    parent = torch.load(anchor_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    parent_proof = read(anchor_root / 'fit.json')
    if (parent['proof'] != parent_proof or (parent_proof['status'], parent_proof['seed'], parent_proof['updates']) != ('SOURCE_FROZEN', 2026113201, 1500) or any(parent_proof[k] for k in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected source-only DURA-anchor gain')
    gain = PacketR17Gain(32).to(DEVICE).eval().requires_grad_(False)
    gain.load_state_dict(parent['weights'], strict=True)
    gate = PhysicalPacketGate().to(DEVICE).train()
    optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=1e-6)
    started = monotonic()
    for step in range(1, STEPS + 1):
        indices = rng.choice(active, BATCH, replace=False)
        observed = as_complex(received[indices])
        scale = packet_scale(observed)
        y, clean = observed / scale, as_complex(source[indices]) / scale
        with torch.no_grad():
            anchor = complex_iq(dura(pair(y))[0]).clone()
            clean_anchor = complex_iq(dura(pair(clean))[0]).clone()
            r, _ = r17(y)
            rc, _ = r17(clean)
            _, action, _ = action_model.frozen.estimate(pair(y))
            _, clean_action, _ = action_model.frozen.estimate(pair(clean))
            gain_anchor = gain(y, anchor, r, action)
            gain_clean = gain(clean, clean_anchor, rc, clean_action)
        output, weight = gate(y, gain_anchor, r, action)
        preserved, _ = gate(clean, gain_clean, rc, clean_action)
        error = output - clean
        power = torch.fft.fft(clean, norm='ortho').abs().square()
        spectral = (torch.fft.fft(error, norm='ortho').abs().square() / (.03 + power)).log1p().mean()
        loss = (error.abs().square().mean() + .3 * spectral +
                2. * (preserved-gain_clean).abs().square().mean() +
                .1 * (weight-.5).square().mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            gradient = gate.net[-1].weight.grad
            if not torch.isfinite(gradient).all() or not bool(gradient.norm() > 0):
                raise ValueError('Physical gate must receive finite nonzero gradient')
        norm = torch.nn.utils.clip_grad_norm_(gate.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source loss')
        optimizer.step()
        schedule.step()
        if step == 1 or step % 50 == 0:
            print('WISIG_PHYSICAL_GATE_FIT', step, float(loss.detach()), float(norm), flush=True)
    torch.cuda.synchronize()
    proof = dict(status='SOURCE_FROZEN', dataset='wisig', seed=SEED, updates=STEPS, batch=BATCH,
                 U_exposures=STEPS*BATCH, U_pool=len(active), F_reads=0, TX_reads=0, V_reads=0, target_reads=0,
                 physical_teachers='fixed source DURA-anchor gain and R17', parent=ANCHOR_PARENT,
                 fixed_R02_R07_R17=True, gate_parameters=sum(x.numel() for x in gate.parameters()),
                 seconds=monotonic()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root = Path(rt['run_root'])
    with (root/'gate.pt').open('xb') as stream:
        torch.save(dict(weights=gate.state_dict(), proof=proof), stream)
    write(root/'fit.json', proof)


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        gpu = next(x for x in (7, 2, 3, 6, 1, 4, 0, 5) if x in free_gpus())
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (root/'fit.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'fit', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write(root/'state.json', dict(status='FIT', pid=proc.pid, gpu=gpu), exclusive=False)
        if proc.wait():
            raise RuntimeError('Source fit failed; preserve partial outputs')
        write(root/'state.json', dict(status='SOURCE_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    rt0 = read(context)
    rt = {key: rt0[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              external_releases=[str(runs/x) for x in (base.PARENT, base.ACTION_CACHE_RUN, R69_RUN, ANCHOR_PARENT)] +
              [str(releases/R69_RELEASE), str(releases/'20261125-phase1-wisig-native-fir-source-m4-r01-release')])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'fit'):
        commands.add_parser(action).add_argument('runtime', type=Path)
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'publish':
        publish(**args)
    elif action == 'dispatch':
        dispatch(args['runtime'])
    else:
        fit(read(args['runtime']))
