"""Train LoRa R02/R07/R17 and real gain from lawful original source weights."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_hard_margin import hard_margin_loss
from experiments.pamf_lora_main.dura_real_gain_no_harm import no_harm_loss
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_anchor_unroll
from experiments.pamf_restoration.models import pair
from experiments.pamf_lora_main.dura_real_gain_wisig_packet_contrast import pair_contrastive
from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale, paired


RUN = '20261128-phase1-lora-multiscene-noharm-s2026114505-r01'
PROBE_PARENT = '20261128-phase1-lora-r07-2d-diverse-s2026113273-r01'
BROAD_PARENT = '20261128-phase1-lora-r07-broad-source-s2026113081-r01'
GROUP_PARENT = '20261128-phase1-lora-r07-group-robust-s2026113017-r01'
R69_SCREEN = '20261128-phase1-lora-adapted-r69-source-screen-s2026113041-r01'
PACKET2D_SCREEN = '20261128-phase1-lora-r07-packet2d-s2026113057-r01'
CONTRAST_PARENT = '20261128-phase1-lora-r07-packet-contrast-s2026112977-r01'
REPLICATE_SCREEN = '20261128-phase1-lora-r07-contrast-replicate-s2026113001-r01'
GATE_SCREEN = '20261128-phase1-lora-r17-packet-gate-s2026112993-r01'
COARSE_SCREEN = '20261128-phase1-lora-r02-coarse-joint-s2026112961-r01'
PRIOR_SCREEN = '20261128-phase1-lora-r17-prior-joint-s2026112941-r01'
ACTION_PREVIOUS = '20261128-phase1-lora-r07-action-joint-s2026112929-r01'
FULL_PREVIOUS = '20261128-phase1-lora-r17-full-source-s2026112921-r01'
ANCHOR_PREVIOUS = '20261128-phase1-lora-r17-anchor-unroll-s2026112913-r01'
AMPLITUDE_PREVIOUS = '20261128-phase1-lora-r17-amplitude-gain-s2026112897-r01'
RETENTION_PREVIOUS = '20261128-phase1-lora-r17-recognition-retain-s2026112885-r01'
PREVIOUS = '20261128-phase1-lora-r17-realgain-e104-s2026112861-r01'
JOINT_PREVIOUS = '20261128-phase1-lora-joint-r17-realgain-s2026112873-r01'
SEED, STEPS, ROLE_BATCH, COUNT = 2026114505, 3000, 5, 300
VIEWS = ('clean', 'practical_low_urban')
MODES = ('direct', 'lora_native_r17', 'real_gain', 'adapted_r69', 'joint_fusion')
SCENES = ('practical_low_urban', 'practical_mid_urban', 'practical_high_urban',
          'practical_low_suburban', 'practical_mid', 'practical_high')


def recognition_retention(logits, baseline_logits, targets, active):
    ce = F.cross_entropy(logits, targets, reduction='none')
    base_ce = F.cross_entropy(baseline_logits, targets, reduction='none')
    kl = F.kl_div(F.log_softmax(logits, dim=-1), F.softmax(baseline_logits, dim=-1), reduction='none').sum(-1)
    weights = active.to(ce.dtype)
    return ((ce + 2. * (ce - base_ce).relu() + .5 * kl) * weights).sum() / weights.sum().clamp_min(1)


def normalize_pair(clean, observed):
    scale = packet_scale(observed)
    return clean / scale, observed / scale


def source_training_pairs(joint, source, contract, root):
    from concurrent.futures import ThreadPoolExecutor
    from leo_practical.channel import normalize_input
    from experiments.pamf_lora_main.w24_native_full import native_full_view
    rng = np.random.default_rng(SEED + 4)
    labels = joint.training_labels(source, contract)
    records = []
    for role in ('L_s', 'U_s'):
        packets, receivers, ids, _ = joint.source_role(source, contract, role)
        if role == 'L_s':
            selected = np.sort(np.concatenate([rng.choice(np.flatnonzero((receivers == rx) & (labels == label)), 56, replace=False)
                                               for rx in joint.SOURCE for label in range(10)]))
        else:
            selected = np.sort(np.concatenate([rng.choice(np.flatnonzero(receivers == rx), 1000, replace=False)
                                               for rx in joint.SOURCE]))
        records.append((np.asarray(packets[selected]), receivers[selected], ids[selected], selected))
    clean_raw = np.concatenate((records[0][0], records[1][0]))
    receivers = np.concatenate((records[0][1], records[1][1]))
    ids = np.concatenate((records[0][2], records[1][2]))
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Source L/U physical packets must be distinct')
    selected_labels = np.asarray(labels)[records[0][3]]
    source_scenes = np.empty(len(ids), dtype='<U32')
    for rx in joint.SOURCE:
        for label in range(10):
            positions = np.flatnonzero((receivers[:2800] == rx) & (selected_labels == label))
            if len(positions) != 56:
                raise ValueError('Expected 56 source L per receiver and class')
            positions = rng.permutation(positions)
            for scene, part in zip(SCENES, np.split(positions, (28, 34, 40, 46, 51)), strict=True):
                source_scenes[part] = scene
        positions = 2800 + np.flatnonzero(receivers[2800:] == rx)
        if len(positions) != 1000:
            raise ValueError('Expected 1000 source U per receiver')
        positions = rng.permutation(positions)
        for scene, part in zip(SCENES, np.split(positions, (500, 600, 700, 800, 900)), strict=True):
            source_scenes[part] = scene
    normalized = np.stack([normalize_input(value)[0] for value in clean_raw]).astype(np.complex64)
    def generate(i):
        return native_full_view(clean_raw[i], str(source_scenes[i]), str(receivers[i]), str(ids[i]),
                                'dura-fusion-source-train-2026114505')
    with ThreadPoolExecutor(max_workers=4) as pool:
        observed = []
        for i, value in enumerate(pool.map(generate, range(len(clean_raw))), 1):
            observed.append(value)
            if i % 128 == 0:
                print('LORA_SOURCE_FULL_GENERATE', i, len(clean_raw), flush=True)
    observed = np.stack(observed)
    with (root / 'train-source-ids.npz').open('xb') as stream:
        np.savez(stream, ids=ids, receivers=receivers, scenes=source_scenes, L_count=2800, U_count=5000)
    return normalized, observed, selected_labels, receivers, source_scenes


def fit(rt):
    joint, native, old, contract, reader, tracker, baseline, r17 = boot(rt)
    source = Path(old['source_root'])
    r17.coarse.requires_grad_(True)
    r17.estimator.requires_grad_(True)
    r17.priors.requires_grad_(True)
    preparation_started = monotonic()
    clean_source, observed_source, labels, source_receivers, source_scenes = source_training_pairs(joint, source, contract, Path(rt['run_root']))
    preparation_seconds = monotonic() - preparation_started
    torch.manual_seed(SEED)
    gain = PacketR17Gain(1024).to(DEVICE).train()
    torch.nn.init.normal_(gain.net[-1].weight, mean=0., std=1e-4)
    physical_r17 = native.dura_model(Path(rt['project']) / 'runs' / LORA_ACTION, contract, DEVICE).eval().requires_grad_(False)
    rng = np.random.default_rng(SEED)
    simulator_rng = torch.Generator(device=DEVICE).manual_seed(SEED + 7)
    opt = torch.optim.AdamW([{'params': r17.coarse.parameters(), 'lr': 1e-6},
                             {'params': r17.estimator.parameters(), 'lr': 5e-6},
                             {'params': r17.priors.parameters(), 'lr': 1e-6},
                             {'params': gain.parameters(), 'lr': 5e-5}], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-6)
    accepted = 0
    started = monotonic()
    for step in range(1, STEPS + 1):
        selected_classes = rng.choice(10, ROLE_BATCH, replace=False).tolist()
        scene = rng.choice(SCENES, p=(.5, .1, .1, .1, .1, .1))
        li = np.asarray([rng.choice(np.flatnonzero((source_receivers[:2800] == rx) & (labels == label) &
                                                   (source_scenes[:2800] == scene)))
                         for rx,label in zip(joint.SOURCE,selected_classes,strict=True)])
        ui = np.asarray([rng.choice(np.flatnonzero((source_receivers[2800:] == rx) &
                                                   (source_scenes[2800:] == scene))) for rx in joint.SOURCE])
        indices = np.concatenate((li, 2800 + ui))
        clean, observed = normalize_pair(as_complex(clean_source[indices]), as_complex(observed_source[indices]))
        with torch.no_grad():
            p, _ = baseline(observed)
            pc, _ = baseline(clean)
            prior_wave = physical_r17(observed)
            choose_prior = ((prior_wave-clean).abs().square().mean(-1) < (p-clean).abs().square().mean(-1))
            physical_teacher = torch.where(choose_prior[:, None], prior_wave, p)
            clean_ap, _ = joint.normalize_aperture(tracker.aperture(clean))
            confidence, pseudo = reader(clean_ap)[0][ROLE_BATCH:].softmax(-1).max(-1)
            active_u = confidence >= .95
            base_ap, _ = joint.normalize_aperture(tracker.aperture(p))
            base_logits = reader(base_ap)[0]
            clean_base_ap, _ = joint.normalize_aperture(tracker.aperture(clean))
            clean_base_logits = reader(clean_base_ap)[0]
            clean_gain_ap, _ = joint.normalize_aperture(tracker.aperture(pc))
            clean_gain_logits = reader(clean_gain_ap)[0]
        output = fused_anchor_unroll(r17, gain, observed, p, train_action=True)
        preserved = fused_anchor_unroll(r17, gain, clean, pc, train_action=True)
        aperture, _ = joint.normalize_aperture(tracker.aperture(output))
        logits = reader(aperture)[0]
        preserved_ap, _ = joint.normalize_aperture(tracker.aperture(preserved))
        preserved_logits = reader(preserved_ap)[0]
        targets = torch.cat((torch.as_tensor(labels[li], device=DEVICE, dtype=torch.long), pseudo))
        active = torch.cat((torch.ones(ROLE_BATCH, device=DEVICE, dtype=torch.bool), active_u))
        group_losses = torch.stack([recognition_retention(logits[[j, ROLE_BATCH+j]], base_logits[[j, ROLE_BATCH+j]],
                                                          targets[[j, ROLE_BATCH+j]], active[[j, ROLE_BATCH+j]])
                                    for j in range(ROLE_BATCH)])
        robust = .5 * (torch.logsumexp(group_losses / .5, dim=0) - np.log(ROLE_BATCH))
        recognition = group_losses.mean() + .5 * robust
        class_losses = torch.stack([recognition_retention(logits[(targets==label)&active],
                                  base_logits[(targets==label)&active], targets[(targets==label)&active],
                                  active[(targets==label)&active]) for label in selected_classes])
        class_robust = .5 * (torch.logsumexp(class_losses / .5, dim=0) - np.log(ROLE_BATCH))
        clean_ce = F.cross_entropy(preserved_logits, targets, reduction='none')
        direct_clean_ce = F.cross_entropy(clean_base_logits, targets, reduction='none')
        clean_excess = (clean_ce-direct_clean_ce).relu()
        clean_class_losses = torch.stack([clean_excess[(targets==label)&active].mean() for label in selected_classes])
        clean_class_robust = .5 * (torch.logsumexp(clean_class_losses / .5, dim=0) - np.log(ROLE_BATCH))
        margin = hard_margin_loss(logits, base_logits, targets, active)
        protected = no_harm_loss(logits, base_logits, targets, active)
        protected_clean = no_harm_loss(preserved_logits, clean_gain_logits, targets, active)
        clean_kl = F.kl_div(F.log_softmax(preserved_logits, -1), F.softmax(clean_base_logits, -1), reduction='batchmean')
        wave = (output - clean).abs().square().mean()
        clean_keep = (preserved - clean).abs().square().mean()
        _, simulated, exact_action, expected_variance = native.source_pair(as_complex(clean_source[indices]), simulator_rng)
        _, estimated_action, estimated_variance = r17.estimate(pair(simulated))
        action_supervision = native.action_loss(estimated_action, estimated_variance, exact_action, expected_variance, simulated, simulator_rng)
        loss = recognition + .5 * class_robust + clean_class_robust + .75 * margin + 2. * clean_kl + .1 * wave + 1.5 * clean_keep + .1 * pair_contrastive(output, clean) + .05 * action_supervision + .2 * (output - physical_teacher).abs().square().mean() + protected + 2. * protected_clean
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            head = gain.net[-1].weight.grad.flatten(1).norm(dim=1)
            modules = (r17.coarse, r17.estimator, r17.priors)
            grads = [[p.grad for p in module.parameters() if p.grad is not None] for module in modules]
            if (not torch.isfinite(head).all() or not bool((head > 0).all()) or any(not group for group in grads) or
                any(not all(torch.isfinite(g).all() for g in group) for group in grads) or
                any(not any(bool(g.norm()>0) for g in group) for group in grads)):
                raise ValueError('Gain and each R02/R07/R17 module require finite nonzero gradients')
        norms = [torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
                 for module in (r17.coarse, r17.estimator, r17.priors, gain)]
        norm = torch.stack(norms).max()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source-only recognition retention loss')
        opt.step()
        schedule.step()
        accepted += int(active_u.sum())
        if step == 1 or step % 50 == 0:
            print('LORA_BALANCED_RESTORE_FIT', step, float(loss.detach()), float(norm), flush=True)
    torch.cuda.synchronize()
    proof = dict(status='SOURCE_FROZEN', dataset='lora', seed=SEED, updates=STEPS,
                 labeled_exposures=STEPS * ROLE_BATCH, unlabeled_exposures=STEPS * ROLE_BATCH,
                 accepted_pseudolabels=accepted, pseudo_threshold=.95, F_frozen=True,
                 U_truth_reads=0, V_reads=0, target_reads=0, source_L_pool=2800, source_U_pool=5000, parent=LORA_ACTION, parent_updates=0, physical_teachers='realgain and source R17; source clean-IQ oracle, training only',
                 channel_preparation_seconds=preparation_seconds, channel='full six practical, low urban 50 percent' ,
                 R02_trainable=True, R07_trainable=True, R17_priors_trainable=True, gradient_clip_per_module=1., source_labeled_per_rx_per_class=56, class_robust=True, clean_class_regret=True, baseline_correct_margin_protection=True, clean_gain_margin_protection=True,
                 params=sum(p.numel() for p in gain.parameters()), seconds=monotonic()-started,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root = Path(rt['run_root'])
    with (root / 'gain.pt').open('xb') as stream:
        torch.save(dict(weights=gain.state_dict(), estimator=r17.estimator.state_dict(), coarse=r17.coarse.state_dict(), priors=r17.priors.state_dict(), proof=proof), stream)
    write(root / 'fit.json', proof)


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        lines = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                         '--format=csv,noheader,nounits'], text=True).splitlines()
        devices = [gpu for gpu, free in (tuple(int(value.strip()) for value in line.split(','))
                                          for line in lines) if free >= 14336]
        if not devices:
            raise RuntimeError('No GPU with 14 GiB free for the measured joint-training batch')
        gpu = next(value for value in (5, 7, 2, 3, 6, 1, 4, 0) if value in devices)
        for action in ('fit',):
            device = None if action == 'score' else gpu
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device is None else str(device),
                       OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
            with (root / f'{action}.log').open('x', encoding='utf-8') as log:
                proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, action, str(runtime)],
                                        env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(root / 'state.json', dict(status=action.upper(), pid=proc.pid, gpu=device), exclusive=False)
            if proc.wait():
                raise RuntimeError(f'{action} failed; preserve partial artifacts')
        write(root / 'state.json', dict(status='SOURCE_FROZEN', gpu=gpu), exclusive=False)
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
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN),
              external_releases=[str(runs / PROBE_PARENT), str(runs / LORA_ACTION), str(runs / LORA_GAIN), str(runs / PREVIOUS), str(runs / JOINT_PREVIOUS), str(runs / RETENTION_PREVIOUS), str(runs / AMPLITUDE_PREVIOUS), str(runs / ANCHOR_PREVIOUS), str(runs / FULL_PREVIOUS), str(runs / ACTION_PREVIOUS), str(runs / PRIOR_SCREEN), str(runs / COARSE_SCREEN), str(runs / CONTRAST_PARENT), str(runs / REPLICATE_SCREEN), str(runs / GATE_SCREEN), str(runs / GROUP_PARENT), str(runs / R69_SCREEN), str(runs / PACKET2D_SCREEN), str(runs / BROAD_PARENT), str(runs / R69_TRAIN), str(runs / R69_GATE),
                                 str(releases / f'{LORA_GAIN}-release'), str(releases / f'{R69_TRAIN}-release'), str(releases / f'{R69_GATE}-release')])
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
        dispatch(**args)
    else:
        fit(read(args['runtime']))
