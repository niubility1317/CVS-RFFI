"""Compare training gradients to exact frozen-source teacher responses."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_joint_clock_screen as joint
from experiments.pamf_lora_main import unified_source_fit_cache as fit_cache
from experiments.pamf_lora_main.unified_sync_gain_model import advance


MODULE = 'experiments.pamf_lora_main.unified_teacher_gradient_probe'
RUN = '20261201-phase1-unified-teacher-gradient-source-s2026120101-r01'
SEED, PACKETS = 2026120101, 64
EPSILONS = (.01, .03)
ACTIVE_THRESHOLD = .02
SCENES = ('clean', 'practical_high', 'practical_low_urban')
EDITS = ('radial_fir', 'phase_fir', 'phase_ramp', 'autograd')
GPUS = joint.GPUS


def smooth_margin(logits, labels):
    wanted = logits.gather(1, labels[:, None]).squeeze(1)
    other = logits.masked_fill(F.one_hot(labels, num_classes=logits.shape[1]).bool(), -torch.inf)
    return wanted - other.logsumexp(dim=1)


def rms(signal):
    return signal.abs().square().mean(dim=-1, keepdim=True).clamp_min(1.e-12).sqrt()


def normalized_directions(iq, grad):
    offset = torch.full((len(iq),), 2, dtype=torch.long, device=iq.device)
    future, past = advance(iq, offset, keep=iq), advance(iq, -offset, keep=iq)
    grid = torch.linspace(-.5, .5, iq.shape[-1], device=iq.device)
    edits = torch.stack(((future + past) / 2 - iq, (future - past) / 2, 1j * iq * grid, grad))
    return edits / rms(edits) * rms(iq)


@torch.no_grad()
def paired_slopes(teacher, iq, labels, *, smoke=False):
    with torch.enable_grad():
        inputs = iq.detach().requires_grad_(True)
        logits = teacher(inputs)
        base = smooth_margin(logits, labels)
        derivative, = torch.autograd.grad(base.sum(), inputs)
    if not bool(logits.isfinite().all() & derivative.isfinite().all()):
        raise FloatingPointError('Expected finite exact scores and a finite training gradient')
    if smoke:
        torch.testing.assert_close(teacher(iq), logits.detach(), rtol=1.e-5, atol=1.e-5)
    directions = normalized_directions(iq, derivative)
    backward = (derivative.conj() * directions).real.sum(dim=-1)
    rows = []
    for epsilon in EPSILONS:
        plus, minus = iq + epsilon * directions, iq - epsilon * directions
        trial = torch.cat((plus, minus)).flatten(0, 1)
        exact = smooth_margin(teacher(trial), labels.repeat(2 * len(EDITS))).reshape(2, len(EDITS), len(iq))
        finite = (exact[0] - exact[1]) / (2 * epsilon)
        directed = torch.where(backward >= 0, exact[0], exact[1]) - base.detach()
        if not bool(finite.isfinite().all() & directed.isfinite().all()):
            raise FloatingPointError('Nonfinite teacher response to the fixed perturbation')
        rows.extend((finite, directed))
    raw_agrees = logits.argmax(1) == labels
    return torch.stack((backward, *rows)), raw_agrees


def sign_counts(left, right, keep):
    valid = keep & (right.abs() >= ACTIVE_THRESHOLD)
    return dict(compared=int(valid.sum()), agreement=int(((left * right > 0) & valid).sum()))


def summarize(samples, raw_agrees):
    result = {}
    keep = torch.ones_like(raw_agrees)
    for edit, (backward, delta01, step01, delta03, step03) in zip(EDITS, samples.unbind(1), strict=True):
        active_both = delta01.abs() >= ACTIVE_THRESHOLD
        result[edit] = dict(agreement_01=sign_counts(backward, delta01, keep),
                            agreement_03=sign_counts(backward, delta03, keep),
                            disagreement_packets_01=sign_counts(backward, delta01, ~raw_agrees),
                            between_steps=sign_counts(delta01, delta03, active_both),
                            preferred_move_improves_01=int((step01 > 1.e-4).sum()),
                            preferred_move_improves_03=int((step03 > 1.e-4).sum()),
                            median_preferred_margin_01=float(step01.median()),
                            median_preferred_margin_03=float(step03.median()))
    return result


def fixed_rows():
    choices = {}
    practical = joint.window_screen.VIEWS[1:]
    random = np.random.default_rng(SEED)
    for scene in SCENES[1:]:
        index = practical.index(scene)
        pool = np.arange(index, fit_cache.FIT_COUNT, len(practical))
        choices[scene] = random.choice(pool, PACKETS, replace=False)
    return {'clean': choices[SCENES[-1]], **choices}


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected a registered gradient-probe worker')
    started = time.monotonic()
    _, ids, _ = joint.window_screen.source_with_spawn_path(rt, dataset)
    fit, _ = fit_cache.previous.fit_and_used(np.asarray(ids))
    device = torch.device('cuda')
    clean, practical, clean_logits, _ = fit_cache.load_fit(rt, dataset, fit, device)
    teacher = joint.source_teacher(rt, dataset)
    labels = clean_logits.argmax(1)
    batch = joint.previous.BATCH[dataset]
    views = {}
    for scene, rows in fixed_rows().items():
        indices = torch.as_tensor(rows, dtype=torch.long, device=device)
        candidates = clean if scene == 'clean' else practical
        samples, agreed = [], []
        for indices_batch in indices.split(batch):
            compared, raw_agrees = paired_slopes(teacher, candidates[indices_batch], labels[indices_batch],
                                                 smoke=not views and not samples)
            if not views and not samples:
                print('UNIFIED_TEACHER_GRADIENT_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
            samples.append(compared)
            agreed.append(raw_agrees)
        raw_agrees = torch.cat(agreed)
        views[scene] = dict(packets=len(indices), raw_agrees=int(raw_agrees.sum()),
                            slopes=summarize(torch.cat(samples, dim=2), raw_agrees))
        print('UNIFIED_TEACHER_GRADIENT_VIEW', dataset, scene, flush=True)
    result = dict(status='SOURCE_DIAGNOSTIC', dataset=dataset, code_commit=rt['code_commit'], seed=SEED,
                  source_role='U_s', packets_per_view=PACKETS, cache_run=fit_cache.RUN,
                  epsilons=EPSILONS, active_threshold=ACTIVE_THRESHOLD, source_tx_reads=0, source_v_reads=0,
                  target_reads=0, optimizer_steps=0, elapsed_seconds=time.monotonic()-started, views=views)
    joint.training.write_atomic(Path(rt['run_root']) / dataset / 'diagnostic.json', result)
    print('UNIFIED_TEACHER_GRADIENT_COMPLETE', dataset, flush=True)


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    if any(read(root / side / 'diagnostic.json')['status'] != 'SOURCE_DIAGNOSTIC' for side in GPUS):
        raise ValueError('Incomplete gradient evidence')
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', diagnostic_ready=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('dataset', choices=tuple(GPUS))
    command = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        command.add_argument('--' + name, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    publish = partial(joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
