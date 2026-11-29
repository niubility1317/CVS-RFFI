"""Source-U paired-packet ranking for a DURA/R17 frequency mixture."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_wisig_physical_distill as base
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, WISIG_PACKET, WISIG_PARENT, as_complex
from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura, R69_RUN, R69_RELEASE
from experiments.pamf_lora_main.dura_real_gain_wisig_matched_carrier_train import source_residual_views
from experiments.pamf_restoration.models import complex_iq, pair

RUN = '20261128-phase1-wisig-pair-rank-s2026114593-r01'
SEED, STEPS, BATCH, PER_DOMAIN = 2026114593, 2000, 60, 4


def paired_rank(out, clean):
    """Same-domain physical-packet matching, invariant to global phase."""
    out = out.reshape(-1, PER_DOMAIN, out.shape[-1])
    clean = clean.reshape(-1, PER_DOMAIN, clean.shape[-1])
    out = out / out.abs().square().sum(-1, keepdim=True).clamp_min(1e-8).sqrt()
    clean = clean / clean.abs().square().sum(-1, keepdim=True).clamp_min(1e-8).sqrt()
    similarities = torch.einsum('gik,gjk->gij', out, clean.conj()).abs() / .1
    target = torch.arange(PER_DOMAIN, device=out.device).expand(out.shape[0], -1)
    return torch.nn.functional.cross_entropy(similarities.reshape(-1, PER_DOMAIN),
                                             target.reshape(-1), reduction='none')


def fit(rt):
    project, root = Path(rt['project']), Path(rt['run_root'])
    pipeline = load_dura(project)
    source, allowed, r17, _, _ = base.setup(rt)
    cache = project / 'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache'
    receivers = np.load(cache / 'train/rx.npy', mmap_mode='r', allow_pickle=False)
    days = np.load(cache / 'train/day.npy', mmap_mode='r', allow_pickle=False)
    if receivers.shape != (len(source),) or days.shape != (len(source),):
        raise ValueError('Source receiver and date metadata must match source U order')
    domains = tuple((rx, day) for rx in (1, 3, 4, 6, 8) for day in (1, 2, 3))
    selector = np.random.default_rng(SEED + 4)
    indices = np.sort(np.concatenate([selector.choice(allowed[(receivers[allowed] == rx) & (days[allowed] == day)],
                                                        300, replace=False) for rx, day in domains]))
    if len(indices) != 4500 or len(np.unique(indices)) != 4500:
        raise ValueError('Expected 4500 distinct lawful source U packets')
    pools = {(rx, day): indices[(receivers[indices] == rx) & (days[indices] == day)] for rx, day in domains}
    if any(len(pool) != 300 for pool in pools.values()):
        raise ValueError('Expected 300 source U packets per receiver/date domain')
    preparation = monotonic()
    views = source_residual_views(project, source, indices)
    preparation_seconds = monotonic() - preparation
    positions = {int(index): i for i, index in enumerate(indices)}
    with (root / 'train-source-ids.npz').open('xb') as stream:
        np.savez(stream, source_indices=indices, receivers=receivers[indices], days=days[indices])
    torch.manual_seed(SEED)
    model = FrequencyMix().to(DEVICE).train()
    torch.nn.init.constant_(model.net[-1].bias, 4.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=1e-6)
    rng = np.random.default_rng(SEED)
    started = monotonic()
    for step in range(1, STEPS + 1):
        chosen = np.concatenate([rng.choice(pools[domain], PER_DOMAIN, replace=False) for domain in domains])
        selected = np.asarray([positions[int(index)] for index in chosen], dtype=np.int64)
        received = [as_complex(view[selected]) for view in views]
        clean = as_complex(source[chosen])
        with torch.no_grad():
            anchors = [complex_iq(pipeline(pair(y))[0].clone()) for y in received]
            physical = [r17(y)[0] for y in received]
            clean_anchor = complex_iq(pipeline(pair(clean))[0].clone())
            clean_physical = r17(clean)[0]
        outputs = [model(y, anchor, p)[0] for y, anchor, p in zip(received, anchors, physical, strict=True)]
        preserved, _ = model(clean, clean_anchor, clean_physical)
        scale = clean.abs().square().mean(-1).clamp_min(1e-8)
        wave_values = [(out-clean).abs().square().mean(-1) / scale for out in outputs]
        anchor_values = [(anchor-clean).abs().square().mean(-1) / scale for anchor in anchors]
        wave = sum(wave_values) / len(outputs)
        regret = sum((value-ref).relu() for value, ref in zip(wave_values, anchor_values, strict=True)) / len(outputs)
        keep = (preserved-clean_anchor).abs().square().mean(-1) / scale
        rank_values = [paired_rank(out, clean) for out in outputs]
        with torch.no_grad():
            anchor_ranks = [paired_rank(anchor, clean) for anchor in anchors]
        rank = sum(rank_values) / len(outputs)
        rank_regret = sum((value-ref).relu() for value, ref in zip(rank_values, anchor_ranks, strict=True)) / len(outputs)
        packet_loss = .5 * wave + 2. * regret + 2. * keep + rank + 2. * rank_regret
        domain_losses = packet_loss.reshape(len(domains), PER_DOMAIN).mean(-1)
        robust = .25 * (torch.logsumexp(domain_losses / .25, dim=0) - np.log(len(domains)))
        loss = packet_loss.mean() + .5 * robust
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            grad = model.net[-1].weight.grad
            if grad is None or not torch.isfinite(grad).all() or not bool(grad.norm() > 0):
                raise ValueError('Learned radial gain requires a finite nonzero source gradient')
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source-only learned radial loss')
        optimizer.step()
        schedule.step()
        if step == 1 or step % 50 == 0:
            print('WISIG_PAIR_RANK_FIT', step, float(loss.detach()), float(norm), flush=True)
    torch.cuda.synchronize()
    proof = dict(status='SOURCE_FROZEN', dataset='wisig', seed=SEED, updates=STEPS, batch=BATCH,
                 U_pool=4500, U_exposures=STEPS*BATCH, source_views_per_exposure=2,
                 F_reads=0, TX_reads=0, V_reads=0, target_reads=0, pseudo_labels=0,
                 initialization='new frequency mix biased toward fixed DURA v1; fixed source R17',
                 training_anchor='fixed DURA v1 Graph/RR on actual per-packet received IQ',
                 source_carrier_hz=2450000000, source_view_route='residual/post_sync/noEQ',
                 mix_bounds=[0., 1.], source_regret_reference='DURA waveform and same-domain packet ranking', source_domains='all 5 receiver x 3 day groups; 4 per batch', source_domain_temperature=.25, parameters=sum(p.numel() for p in model.parameters()),
                 preparation_seconds=preparation_seconds, seconds=monotonic()-started,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root / 'gain.pt').open('xb') as stream:
        torch.save(dict(weights=model.state_dict(), proof=proof), stream)
    write(root / 'fit.json', proof)


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        gpu = next(g for g in (0, 7, 2, 3, 6, 1, 4, 5) if g in free_gpus())
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (root / 'fit.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'fit', str(runtime)],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write(root / 'state.json', dict(status='FIT', pid=proc.pid, gpu=gpu), exclusive=False)
        if proc.wait():
            raise RuntimeError('Learned radial source fit failed; preserve partial artifacts')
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
              external_releases=[str(runs / R69_RUN), str(runs / WISIG_PARENT), str(runs / WISIG_PACKET),
                                 str(runs / base.PARENT), str(releases / R69_RELEASE),
                                 str(runs / '20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache'),
                                 str(releases / '20261125-phase1-wisig-native-fir-source-m4-r01-release')])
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
