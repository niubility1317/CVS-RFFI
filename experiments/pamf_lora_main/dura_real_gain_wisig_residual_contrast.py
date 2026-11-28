"""Source-only R07 and gain with paired packet contrastive loss."""

import argparse
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex, wisig_models, wisig_real_prior
from experiments.pamf_lora_main.dura_real_gain_fusion import RealSpectralGain
from experiments.pamf_lora_main.dura_real_gain_amplitude import R17AmplitudeGain
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_unroll
from experiments.pamf_lora_main.dura_real_gain_wisig_joint import original_student
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import load_gain, packet_scale, paired


RUN = '20261128-phase1-wisig-residual-contrast-s2026113257-r01'
STRONG_SCREEN = '20261128-phase1-wisig-r07-action-strong-s2026112937-r01'
CONTINUE_SCREEN = '20261128-phase1-wisig-r07-action-continue-s2026112945-r01'
COARSE_SCREEN = '20261128-phase1-wisig-r02-coarse-joint-s2026112953-r01'
ACTION_PARENT = '20261128-phase1-wisig-r07-action-joint-s2026112925-r01'
JOINT_SCREEN = '20261128-phase1-wisig-r17-internal-joint-s2026112917-r01'
INTERNAL_SCREEN = '20261128-phase1-wisig-r17-internal-gain-s2026112909-r01'
AMPLITUDE_SCREEN = '20261128-phase1-wisig-r17-amplitude-gain-s2026112905-r01'
URBAN_PARENT = '20261128-phase1-wisig-r17-urban-source-s2026112893-r01'
DOSE_SCREEN = '20261128-phase1-wisig-r17-gain-dose-s2026112901-r01'
PREVIOUS_SCREEN = '20261128-phase1-wisig-r17-full-source-s2026112889-r01'
PARENT = '20261128-phase1-dura-realgain-crossdata-s2026112845-r02'
SEED, STEPS, BATCH, RX = 2026113257, 1500, 16, 3
VIEWS = ('clean', 'practical_low_urban')
MODES = ('direct', 'wisig_r17', 'real_gain', 'prior_fusion', 'urban_fusion', 'action_fusion', 'fusion')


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


def pair_contrastive(output, clean):
    restored = F.normalize(torch.view_as_real(output).flatten(1), dim=1)
    target = F.normalize(torch.view_as_real(clean).flatten(1), dim=1)
    logits = restored @ target.T / .1
    return F.cross_entropy(logits, torch.arange(len(output), device=output.device))


def configure_action(model):
    model.requires_grad_(False)
    model.frozen.estimator.requires_grad_(True)
    model.eval()
    return model


def fit(rt):
    source, ids, r17, real_gain, _ = setup(rt)
    original = configure_action(original_student(Path(rt['project'])))
    cache = Path(rt['project']) / 'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache'
    observed_file = cache / 'epochs/01/residual.npy'
    observed = np.load(observed_file, mmap_mode='r', allow_pickle=False)
    quantile = np.load(cache / 'epochs/01/quantile.npy', allow_pickle=False)
    scenes = np.load(cache / 'epochs/01/scene.npy', allow_pickle=False)
    if observed.shape != source.shape or quantile.shape != (len(source),):
        raise ValueError('Registered source residual-channel observations do not match clean source order')
    active = urban_training_indices(ids, quantile, scenes)
    if not len(active):
        raise ValueError('No permitted U residual-channel observations')
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = R17AmplitudeGain(32).to(DEVICE).train()
    optimizer = torch.optim.AdamW([{'params': original.frozen.estimator.parameters(), 'lr': 1e-5},
                                  {'params': model.parameters(), 'lr': 1e-4}], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=1e-6)
    started = monotonic()
    for step in range(1, STEPS + 1):
        indices = rng.choice(active, BATCH, replace=False)
        y = as_complex(observed[indices])
        scale = packet_scale(y)
        y = y / scale
        clean = as_complex(source[indices]) / scale
        with torch.no_grad():
            p, _ = r17(y)
            pc, _ = r17(clean)
            r, rc = real_gain(y), real_gain(clean)
        output, action = fused_unroll(original, model, y, r, train_action=True, return_action=True)
        preserved = fused_unroll(original, model, clean, rc, train_action=True)
        if step == 1:
            torch.testing.assert_close(output, p, rtol=1e-5, atol=1e-6)
        error = output - clean
        power = torch.fft.fft(clean, norm='ortho').abs().square()
        spectral = (torch.fft.fft(error, norm='ortho').abs().square() / (.03 + power)).log1p().mean()
        keep = (preserved - pc).abs().square().mean()
        retention = (output - p).abs().square().mean()
        physical = (action(clean) - y).abs().square().mean()
        loss = error.abs().square().mean() + .3 * spectral + 1.5 * keep + .5 * retention + .1 * physical + .1 * pair_contrastive(output, clean)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = model.net[-1].weight.grad.flatten(1).norm(dim=1)
        if step == 1:
            action_grads = [p.grad.norm() for p in original.frozen.estimator.parameters() if p.grad is not None]
            if (not torch.isfinite(gradient).all() or not bool((gradient > 0).all()) or not action_grads
                    or not any(bool(torch.isfinite(g) and g > 0) for g in action_grads)
                    or any(p.grad is not None for p in original.prior.parameters())
                    or any(p.grad is not None for p in original.frozen.coarse.parameters())):
                raise ValueError('Gain and R07 estimator must train; R02/R17 priors remain frozen')
        norm = torch.nn.utils.clip_grad_norm_([*model.parameters(), *original.frozen.estimator.parameters()], 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source-only loss')
        optimizer.step()
        schedule.step()
        if step == 1 or step % 50 == 0:
            print('WISIG_RESIDUAL_CONTRAST_FIT', step, float(loss.detach()), float(norm), flush=True)
    torch.cuda.synchronize()
    proof = dict(status='SOURCE_FROZEN', dataset='wisig', seed=SEED, updates=STEPS, batch=BATCH,
                 U_exposures=STEPS * BATCH, U_pool=len(active), F_reads=0, TX_reads=0, V_reads=0,
                 target_reads=0, R02_trainable=False, R07_trainable=True, R17_priors_trainable=False,
                 R17_parameters=sum(p.numel() for p in original.parameters()),
                 parameters=sum(p.numel() for p in model.parameters()),
                 seconds=monotonic()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root = Path(rt['run_root'])
    with (root / 'gain.pt').open('xb') as stream:
        torch.save(dict(weights=model.state_dict(), estimator=original.frozen.estimator.state_dict(), proof=proof), stream)
    write(root / 'fit.json', proof)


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
        for action in ('fit',):
            device = None if action == 'score' else gpu
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device is None else str(device),
                       OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
            args = [sys.executable, '-u', '-m', __spec__.name, action, str(runtime)]
            with (root / f'{action}.log').open('x', encoding='utf-8') as log:
                proc = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(state, dict(status=action.upper(), pid=proc.pid, gpu=device), exclusive=False)
            print('WISIG_RESIDUAL_CONTRAST_WORKER', action, proc.pid, device, flush=True)
            if proc.wait():
                raise RuntimeError(f'{action} failed; preserve partial artifacts')
        write(state, dict(status='SOURCE_FROZEN', gpu=gpu),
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
              external_releases=[str(runs / PARENT), str(runs / PREVIOUS_SCREEN), str(runs / URBAN_PARENT), str(runs / DOSE_SCREEN), str(runs / AMPLITUDE_SCREEN), str(runs / INTERNAL_SCREEN), str(runs / JOINT_SCREEN), str(runs / ACTION_PARENT), str(runs / STRONG_SCREEN), str(runs / CONTINUE_SCREEN), str(runs / COARSE_SCREEN),
                 str(releases / '20261125-phase1-wisig-native-fir-source-m4-r01-release')])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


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
