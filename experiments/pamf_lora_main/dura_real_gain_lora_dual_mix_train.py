"""Train a source-guided real-frequency mix of frozen LoRa R17 and real gain."""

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
from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix
from experiments.pamf_lora_main.dura_real_gain_no_harm import no_harm_loss
from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale

RUN = '20261128-phase1-lora-dual-mix-s2026114569-r01'
SEED, STEPS, ROLE_BATCH = 2026114569, 3000, 5


def fit(rt):
    joint, _, old, contract, reader, tracker, baseline, r17 = boot(rt)
    from experiments.pamf_lora_main.dura_real_gain_lora_multiscene_noharm_train import source_training_pairs, SCENES
    source, root = Path(old['source_root']), Path(rt['run_root'])
    preparation = monotonic()
    clean_source, observed_source, labels, receivers, scenes = source_training_pairs(joint, source, contract, root)
    preparation_seconds = monotonic() - preparation
    torch.manual_seed(SEED)
    mix = FrequencyMix().to(DEVICE).train()
    torch.nn.init.constant_(mix.net[-1].bias, 4.)
    optimizer = torch.optim.AdamW(mix.parameters(), lr=1e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=1e-6)
    rng = np.random.default_rng(SEED)
    accepted = 0
    started = monotonic()
    for step in range(1, STEPS + 1):
        classes = rng.choice(10, ROLE_BATCH, replace=False).tolist()
        scene = rng.choice(SCENES, p=(.5, .1, .1, .1, .1, .1))
        li = np.asarray([rng.choice(np.flatnonzero((receivers[:2800] == rx) & (labels == label) &
                                                    (scenes[:2800] == scene)))
                         for rx, label in zip(joint.SOURCE, classes, strict=True)])
        ui = np.asarray([rng.choice(np.flatnonzero((receivers[2800:] == rx) &
                                                   (scenes[2800:] == scene))) for rx in joint.SOURCE])
        indices = np.concatenate((li, 2800 + ui))
        raw, clean_raw = as_complex(observed_source[indices]), as_complex(clean_source[indices])
        scale = packet_scale(raw)
        observed, clean = raw / scale, clean_raw / scale
        with torch.no_grad():
            anchor = baseline(observed)[0]
            physical = r17(observed)
            clean_anchor = baseline(clean)[0]
            clean_physical = r17(clean)
            clean_ap, _ = joint.normalize_aperture(tracker.aperture(clean))
            confidence, pseudo = reader(clean_ap)[0][ROLE_BATCH:].softmax(-1).max(-1)
            base_ap, _ = joint.normalize_aperture(tracker.aperture(anchor))
            base_logits = reader(base_ap)[0]
            clean_gain_ap, _ = joint.normalize_aperture(tracker.aperture(clean_anchor))
            clean_gain_logits = reader(clean_gain_ap)[0]
        output, weight = mix(observed, anchor, physical)
        preserved, _ = mix(clean, clean_anchor, clean_physical)
        aperture, _ = joint.normalize_aperture(tracker.aperture(output))
        logits = reader(aperture)[0]
        clean_aperture, _ = joint.normalize_aperture(tracker.aperture(preserved))
        clean_logits = reader(clean_aperture)[0]
        targets = torch.cat((torch.as_tensor(labels[li], device=DEVICE, dtype=torch.long), pseudo))
        active = torch.cat((torch.ones(ROLE_BATCH, device=DEVICE, dtype=torch.bool), confidence >= .95))
        recognition = (F.cross_entropy(logits, targets, reduction='none') * active).sum() / active.sum().clamp_min(1)
        protection = no_harm_loss(logits, base_logits, targets, active)
        clean_protection = no_harm_loss(clean_logits, clean_gain_logits, targets, active)
        wave = (output-clean).abs().square().mean()
        keep = (preserved-clean_anchor).abs().square().mean()
        smooth = (weight[:, 1:]-weight[:, :-1]).square().mean()
        loss = recognition + protection + 2.*clean_protection + .1*wave + 2.*keep + .01*smooth
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            grad = mix.net[-1].weight.grad
            if grad is None or not torch.isfinite(grad).all() or not bool(grad.norm() > 0):
                raise ValueError('Frozen E104 must guide the new source frequency mix')
        norm = torch.nn.utils.clip_grad_norm_(mix.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source-guided frequency mix loss')
        optimizer.step()
        schedule.step()
        accepted += int((confidence >= .95).sum())
        if step == 1 or step % 50 == 0:
            print('LORA_DUAL_MIX_FIT', step, float(loss.detach()), float(norm), flush=True)
    torch.cuda.synchronize()
    proof = dict(status='SOURCE_FROZEN', dataset='lora', seed=SEED, updates=STEPS,
                 source_L_pool=2800, source_U_pool=5000, labeled_exposures=STEPS*ROLE_BATCH,
                 unlabeled_exposures=STEPS*ROLE_BATCH, accepted_pseudolabels=accepted,
                 pseudo_threshold=.95, F_frozen=True, U_truth_reads=0, V_reads=0, target_reads=0,
                 physical_sources='fixed original native R17 and source-trained native real gain',
                 gain_bounds=[0., 1.], source_selector_seed=2026114509,
                 source_channel_namespace='dura-fusion-source-train-2026114505',
                 parameters=sum(p.numel() for p in mix.parameters()), preparation_seconds=preparation_seconds,
                 seconds=monotonic()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root / 'gain.pt').open('xb') as stream:
        torch.save(dict(weights=mix.state_dict(), proof=proof), stream)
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
            raise RuntimeError('No GPU with 14 GiB free for the real-checkpoint batch')
        gpu = next(g for g in (5, 7, 2, 3, 6, 1, 4, 0) if g in devices)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (root / 'fit.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'fit', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write(root / 'state.json', dict(status='FIT', pid=proc.pid, gpu=gpu), exclusive=False)
        if proc.wait():
            raise RuntimeError('LoRa dual-mix source fit failed; preserve partial artifacts')
        write(root / 'state.json', dict(status='SOURCE_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN),
              external_releases=[str(runs / LORA_ACTION), str(runs / LORA_GAIN), str(releases / f'{LORA_GAIN}-release')])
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
