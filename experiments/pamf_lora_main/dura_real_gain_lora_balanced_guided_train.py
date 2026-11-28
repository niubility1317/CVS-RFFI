"""Train a global LoRa mixture with balanced source-L and source-U guidance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_global_frequency import GlobalFrequencyMix
from experiments.pamf_lora_main.dura_real_gain_frequency_oracle import frequency_oracle_loss
from experiments.pamf_lora_main.dura_real_gain_lora_hard_margin_train import recognition_retention
from experiments.pamf_lora_main.dura_real_gain_hard_margin import hard_margin_loss
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_anchor_unroll

RUN = '20261128-phase1-lora-balanced-guided-s2026113825-r01'
PARENT = '20261128-phase1-lora-r07-hard-margin-s2026113337-r01'
SEED, STEPS, BATCH = 2026113825, 1500, 8


def source_pairs(joint, source, contract, root):
    from leo_practical.channel import normalize_input
    from experiments.pamf_lora_main.w24_native_full import native_full_view
    rng = np.random.default_rng(SEED + 4)
    labeled_values = joint.training_labels(source, contract)
    records = []
    for role in ('L_s', 'U_s'):
        packets, receivers, ids, _ = joint.source_role(source, contract, role)
        selected = np.sort(np.concatenate([rng.choice(np.flatnonzero(receivers == rx), 100, replace=False)
                                           for rx in joint.SOURCE]))
        records.append((np.asarray(packets[selected]), receivers[selected], ids[selected], selected))
    values = np.concatenate((records[0][0], records[1][0]))
    rx = np.concatenate((records[0][1], records[1][1]))
    selected_ids = np.concatenate((records[0][2], records[1][2]))
    if len(np.unique(selected_ids)) != 1000:
        raise ValueError('Expected 1000 distinct lawful source-L/U packets')
    clean = np.stack([normalize_input(x)[0] for x in values]).astype(np.complex64)

    def simulate(i):
        return native_full_view(values[i], 'practical_low_urban', str(rx[i]), str(selected_ids[i]),
                                'lora-balanced-guided-source-2026113825')
    with ThreadPoolExecutor(max_workers=4) as pool:
        observed = np.stack(list(pool.map(simulate, range(len(values)))))
    with (root / 'train-source-ids.npz').open('xb') as stream:
        np.savez(stream, ids=selected_ids, receivers=rx, L_count=500, U_count=500)
    return clean, observed, np.asarray(labeled_values)[records[0][3]]


def fit(rt):
    joint, native, old, contract, reader, tracker, baseline, r17 = boot(rt)
    root, project = Path(rt['run_root']), Path(rt['project'])
    parent_root = project / 'runs' / PARENT
    checkpoint = torch.load(parent_root / 'gain.pt', map_location=DEVICE, weights_only=True)
    proof = read(parent_root / 'fit.json')
    if (checkpoint['proof'] != proof or (proof['status'], proof['seed'], proof['updates']) !=
            ('SOURCE_FROZEN', 2026113337, 1500) or not proof['F_frozen'] or
            any(proof[k] for k in ('U_truth_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected lawful source-only recognition-guided parent')
    r17.estimator.load_state_dict(checkpoint['estimator'], strict=True)
    r17.eval().requires_grad_(False)
    parent_gain = PacketR17Gain(1024).to(DEVICE).eval().requires_grad_(False)
    parent_gain.load_state_dict(checkpoint['weights'], strict=True)
    start = monotonic()
    clean, observed, labels = source_pairs(joint, Path(old['source_root']), contract, root)
    preparation_seconds = monotonic() - start

    @torch.no_grad()
    def features(raw):
        raw = as_complex(raw)
        scale = packet_scale(raw)
        normalized = raw / scale
        prior = baseline(normalized)[0]
        real_gain = baseline(raw)[0] / scale
        parent = fused_anchor_unroll(r17, parent_gain, normalized, prior)
        return torch.stack((normalized, real_gain, parent), dim=1).cpu()

    cached = []
    started = monotonic()
    for raw in (observed, clean):
        cached.append(torch.cat([features(raw[i:i+8]) for i in range(0, len(raw), 8)]))
    clean_norm = torch.cat([(as_complex(clean[i:i+8]) / packet_scale(as_complex(observed[i:i+8]))).cpu()
                            for i in range(0, len(clean), 8)])

    def logits(z):
        aperture, _ = joint.normalize_aperture(tracker.aperture(z))
        return reader(aperture)[0]

    with torch.no_grad():
        clean_logits = torch.cat([logits(cached[1][i:i+8, 0].to(DEVICE)).cpu()
                                  for i in range(0, len(clean), 8)])
        confidence, pseudo = clean_logits.softmax(-1).max(-1)
        active = confidence >= .95
        pseudo[:500] = torch.as_tensor(labels, dtype=torch.long)
        active[:500] = True
    if not bool(active[500:].any()):
        raise ValueError('No source U pseudo-label meets the fixed confidence threshold')
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    gain = GlobalFrequencyMix().to(DEVICE).train()
    optimizer = torch.optim.AdamW(gain.parameters(), lr=1e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=1e-6)
    accepted = 0
    for step in range(1, STEPS + 1):
        idx = torch.tensor(np.concatenate((rng.choice(500, BATCH//2, replace=False),
                                           500 + rng.choice(500, BATCH//2, replace=False))).tolist(), dtype=torch.long)
        y, a, b = cached[0][idx].to(DEVICE).unbind(1)
        yc, ac, bc = cached[1][idx].to(DEVICE).unbind(1)
        target = clean_norm[idx].to(DEVICE)
        mixed, weights = gain(y, a, b)
        preserved, _ = gain(yc, ac, bc)
        with torch.no_grad():
            base_logits = logits(a)
            clean_base_logits = logits(ac)
        mixed_logits = logits(mixed)
        preserved_logits = logits(preserved)
        recognition = recognition_retention(mixed_logits, base_logits, pseudo[idx].to(DEVICE), active[idx].to(DEVICE))
        margin = hard_margin_loss(mixed_logits, base_logits, pseudo[idx].to(DEVICE), active[idx].to(DEVICE))
        clean_kl = F.kl_div(F.log_softmax(preserved_logits, -1), F.softmax(clean_base_logits, -1), reduction='batchmean')
        oracle = frequency_oracle_loss(weights, target, a, b)
        wave = (mixed-target).abs().square().mean()
        keep = (preserved-ac).abs().square().mean()
        smooth = (weights[:,1:] - weights[:,:-1]).square().mean()
        loss = recognition + .75*margin + .25*oracle + .25*wave + 2.*keep + 2.*clean_kl + .01*smooth
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1 and (not torch.isfinite(gain.net[-1].weight.grad).all() or
                          not bool(gain.net[-1].weight.grad.norm() > 0)):
            raise ValueError('Frequency oracle must have finite nonzero gradient')
        norm = torch.nn.utils.clip_grad_norm_(gain.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source IQ loss')
        optimizer.step()
        schedule.step()
        accepted += int(active[idx[BATCH//2:]].sum())
        if step == 1 or step % 50 == 0:
            print('LORA_BALANCED_GUIDED_FIT', step, float(loss.detach()), float(norm), flush=True)
    torch.cuda.synchronize()
    result = dict(status='SOURCE_FROZEN', dataset='lora', seed=SEED, updates=STEPS,
                  source_L_pool=500, source_U_pool=500, U_truth_reads=0, V_reads=0, target_reads=0,
                  F_frozen=True, pseudo_threshold=.95, active_source_U_count=int(active[500:].sum()),
                  accepted_pseudolabel_exposures=accepted, inherited_F_guidance=True, parent=PARENT,
                  source_channel='full practical_low_urban', preparation_seconds=preparation_seconds,
                  feature_and_fit_seconds=monotonic()-started, parameters=sum(p.numel() for p in gain.parameters()),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root / 'gain.pt').open('xb') as stream:
        torch.save(dict(weights=gain.state_dict(), proof=result), stream)
    write(root / 'fit.json', result)


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        gpu = next(g for g in (5, 0, 6, 2, 3, 1, 4, 7) if g in free_gpus())
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        with (root / 'fit.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'fit', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write(root / 'state.json', dict(status='FIT', pid=proc.pid, gpu=gpu), exclusive=False)
        if proc.wait():
            raise RuntimeError('Source fit failed; preserve partial artifacts')
        write(root / 'state.json', dict(status='SOURCE_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN),
              external_releases=[str(runs / x) for x in (PARENT, LORA_ACTION, LORA_GAIN)] +
                                [str(releases / f'{LORA_GAIN}-release')])
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'fit'):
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
        fit(read(args['runtime']))
