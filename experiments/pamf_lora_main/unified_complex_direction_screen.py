"""Distill exact-checked source spectral directions into one IQ-only restorer."""

import argparse
from functools import partial
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_repetition_gain_screen as previous
from experiments.pamf_lora_main import unified_teacher_gradient_probe as gradients
from experiments.pamf_lora_main.unified_complex_direction_model import (
    BAND, COARSE_BOUND, FINE_IMAG_BOUND, FINE_REAL_BOUND, RMS_CAP, UnifiedComplexDirectionRestorer,
)
from experiments.pamf_lora_main.unified_joint_clock_model import UnifiedJointClockRestorer


MODULE = 'experiments.pamf_lora_main.unified_complex_direction_screen'
RUN = '20261201-phase1-unified-complex-direction-source-s2026120111-r01'
SEED, STEPS = 2026120111, 600
BATCH, GPUS = previous.BATCH, previous.GPUS
READOUTS = ('raw', 'joint_clock', 'coarse', 'full')
DOSES = (.01, RMS_CAP)


def partition(ids):
    replica = previous.previous
    joint = replica.joint
    fit, known = joint.previous.fit_and_used(ids)
    panels = (joint.previous.partition(ids)[1], joint.partition(ids)[1],
              replica.partition(ids)[1], previous.partition(ids)[1])
    remaining = ids[~np.isin(ids, np.concatenate((known, *panels)))]
    return fit, np.random.default_rng(SEED + 1).choice(remaining, joint.projection.COUNT, replace=False)


def bounded_field(grad, limit):
    norm = grad.square().mean(dim=(1, 2), keepdim=True).clamp_min(1.e-12).sqrt()
    return limit * (grad / norm).tanh()


@torch.no_grad()
def direction_targets(model, teacher, raw, pseudo, *, exact_repairs_only=False):
    basis = model.analyse(raw)
    groups = (*basis.spectrum.shape[:-1], basis.spectrum.shape[-1] // BAND)
    with torch.enable_grad():
        coarse = raw.real.new_zeros(groups, requires_grad=True)
        fine = torch.zeros_like(basis.spectrum, requires_grad=True)
        base_edit = model.components(basis, coarse, fine).sum(1)
        logits = teacher(raw + basis.scale * base_edit)
        margin = gradients.smooth_margin(logits, pseudo)
        coarse_grad, fine_grad = torch.autograd.grad(margin.sum(), (coarse, fine))
    if not all(bool(value.isfinite().all()) for value in (logits, coarse_grad, fine_grad)):
        raise FloatingPointError('Nonfinite source projector')
    coarse = bounded_field(coarse_grad, COARSE_BOUND)
    fine = torch.complex(bounded_field(fine_grad.real, FINE_REAL_BOUND), bounded_field(fine_grad.imag, FINE_IMAG_BOUND))
    radial, phase = model.components(basis, coarse, fine).unbind(1)
    full = radial + phase
    directions = torch.stack((radial, full))
    parts = radial[None].expand_as(directions)
    sizes = gradients.rms(directions)
    proposals, radial_parts = [], []
    for dose in DOSES:
        strength = (dose / sizes).clamp(max=1)
        proposals.append(strength * directions)
        radial_parts.append(strength * parts)
    full_options, radial_options = torch.cat(proposals), torch.cat(radial_parts)
    outputs = teacher((raw + basis.scale * full_options).flatten(0, 1))
    if not bool(outputs.isfinite().all()):
        raise FloatingPointError('Nonfinite exact proposal readout')
    gain = gradients.smooth_margin(outputs, pseudo.repeat(len(full_options))).unflatten(0, (-1, len(raw))) - margin
    needs_repair = logits.argmax(1) != pseudo
    repaired = (outputs.argmax(1).unflatten(0, (-1, len(raw))) == pseudo) & needs_repair
    dose_order = torch.arange(len(DOSES), device=raw.device).repeat_interleave(2)[:, None]
    smallest = torch.where(repaired, dose_order, len(DOSES)).amin(dim=0)
    eligible = torch.where(repaired.any(0), repaired & (dose_order == smallest), gain > .02) & needs_repair
    if exact_repairs_only:
        eligible = eligible & repaired
    selected = gain.masked_fill(~eligible, -torch.inf).argmax(0)
    enabled = eligible.any(0)
    number = torch.arange(len(raw), device=raw.device)
    stats = dict(radial_repairs=int(repaired[0::2].any(0).sum()), complex_repairs=int(repaired[1::2].any(0).sum()),
                 selected_repairs=int((repaired[selected, number] & enabled).sum()),
                 selected_improvements=int(enabled.sum()))
    weights = torch.where(repaired[selected, number] & enabled, 3., torch.where(enabled, 1.5, 1.))
    return (radial_options[selected, number] * enabled[:, None],
            full_options[selected, number] * enabled[:, None], weights, stats)


@torch.no_grad()
def build_targets(model, teacher, waveforms, raw_logits, clean_logits, batch, *, exact_repairs_only=False):
    pseudo = clean_logits.argmax(1)
    failing = torch.nonzero(raw_logits.argmax(1) != pseudo).flatten()
    radial, full = torch.zeros_like(waveforms), torch.zeros_like(waveforms)
    weights = torch.ones(len(waveforms), device=waveforms.device)
    totals = dict(raw_disagreements=len(failing), radial_repairs=0, complex_repairs=0,
                  selected_repairs=0, selected_improvements=0)
    for indices in failing.split(batch):
        if not len(indices):
            continue
        small, complete, weight, stats = direction_targets(model, teacher, waveforms[indices], pseudo[indices],
                                                           exact_repairs_only=exact_repairs_only)
        for name, count in stats.items():
            totals[name] += count
        radial[indices], full[indices], weights[indices] = small, complete, weight
    return radial, full, weights, totals


def waveform_loss(estimated, expected):
    error = (estimated - expected).abs().square().mean(dim=1) / RMS_CAP ** 2
    demand = gradients.rms(expected).squeeze(1)
    projection = (estimated * expected.conj()).real.mean(dim=1) / demand
    return error + .20 * ((demand - projection) / RMS_CAP).relu()


def fit_objective(model, raw, clean, radial_target, full_target, weight):
    _, radial, full = model.edits(torch.cat((raw, clean)))
    radial, clean_radial = radial.chunk(2)
    full, clean_full = full.chunk(2)
    fit = ((waveform_loss(full, full_target) + .35 * waveform_loss(radial, radial_target)) * weight).mean()
    identity = (clean_full.abs().square().mean() + .35 * clean_radial.abs().square().mean()) / RMS_CAP ** 2
    return fit + .30 * identity


@torch.no_grad()
def readouts(model, baseline, teacher, inputs, batch):
    rows = {}
    for scene, received in inputs.items():
        logits, rms = [], []
        for raw in received.split(batch):
            full, coarse = model(raw, return_radial=True)
            scores = teacher(torch.cat((raw, baseline(raw), coarse, full)))
            if not bool(scores.isfinite().all()):
                raise FloatingPointError('Nonfinite frozen directional restorer scores')
            logits.append(scores.unflatten(0, (len(READOUTS), len(raw))).transpose(0, 1))
            rms.append((gradients.rms(full - raw) / gradients.rms(raw)).squeeze(1))
        rows[scene] = torch.cat(logits), float(torch.cat(rms).median())
    clean_logits = rows['clean'][0][:, 0]
    ref = clean_logits.argmax(1)
    summary = {}
    for scene, (scores, rms) in rows.items():
        matched = scores.argmax(2) == ref[:, None]
        raw = matched[:, 0]
        candidates = {name: gradients.joint.metrics.counts(raw, values)
                      for name, values in zip(READOUTS, matched.unbind(1), strict=True)}
        summary[scene] = dict(candidates=candidates, median_relative_rms=rms,
                              candidate_oracle=gradients.joint.metrics.counts(raw, matched.any(1)))
    low = 'practical_low_urban'
    _, _, _, capacity = build_targets(model, teacher, inputs[low], rows[low][0][:, 0], clean_logits, batch)
    return summary, capacity


def passes(views):
    def net(scene):
        row = views[scene]['candidates']['full']
        return row['recovered'] - row['lost']
    return net('practical_low_urban') >= 6 and net('practical_high') >= 0 and net('clean') >= -2


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered directional restoration worker')
    started = time.monotonic()
    joint, fit_cache = gradients.joint, gradients.fit_cache
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, dataset)
    fit, screen = partition(np.asarray(ids))
    device = torch.device('cuda')
    torch.empty(1, device=device)
    torch.cuda.synchronize()
    begin_cache = time.monotonic()
    clean, raw, clean_logits, raw_logits = fit_cache.load_fit(rt, dataset, fit, device)
    torch.cuda.synchronize()
    cached = time.monotonic()
    torch.manual_seed(SEED)
    model = UnifiedComplexDirectionRestorer().to(device)
    teacher = joint.source_teacher(rt, dataset)
    batch = BATCH[dataset]
    check = raw[:batch]
    target = clean_logits[:batch].argmax(1)
    with torch.no_grad():
        if not torch.equal(model(check), check):
            raise ValueError('Expected identity at initialization')
        _, stored_layout = teacher(torch.cat((clean[:batch], check))).chunk(2)
        torch.testing.assert_close(stored_layout, raw_logits[:batch], rtol=1.e-5, atol=1.e-5)
    direction_targets(model, teacher, check, target)
    print('UNIFIED_COMPLEX_DIRECTION_TEACHER_SMOKE', dataset, 'PASS', flush=True)
    begin_targets = time.monotonic()
    radial, full, weight, fit_capacity = build_targets(model, teacher, raw, raw_logits, clean_logits, batch)
    torch.cuda.synchronize()
    made_targets = time.monotonic()
    root = Path(rt['run_root']) / dataset
    with (root / 'source_targets.pt').open('xb') as stream:
        torch.save(dict(role='U_s', fit_cache=fit_cache.RUN, run=RUN, dataset=dataset, code_commit=rt['code_commit'],
                        ids=torch.tensor(fit.tolist()), radial=radial.cpu(), full=full.cpu(), weight=weight.cpu()), stream)
    train_start = time.monotonic()

    def loss(indices):
        return fit_objective(model, raw[indices], clean[indices], radial[indices], full[indices], weight[indices])

    joint.optimizer.train_steps(model, loss, device, size=len(fit), batch=batch, steps=STEPS, seed=SEED,
                                lr=.0008, label='complex-direction', dataset=dataset)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=rt['code_commit'], seed=SEED,
                 architecture=type(model).__name__, parameters=sum(p.numel() for p in model.parameters()),
                 fit_source_u=len(fit), steps=STEPS, batch=batch, teacher_in_optimizer=False,
                 cached_pairs=fit_cache.RUN, source_tx_reads=0, source_v_reads=0, target_reads=0,
                 fit_capacity=fit_capacity, cache_read_seconds=cached-begin_cache, target_seconds=made_targets-begin_targets,
                 preparation_seconds=train_start-started, training_seconds=time.monotonic()-train_start,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root / 'model.pt').open('xb') as stream:
        torch.save(dict(proof=proof, model=model.state_dict()), stream)
    joint.training.write_atomic(root / 'fit.json', proof)

    baseline = UnifiedJointClockRestorer().to(device)
    previous.previous.load_parent(SimpleNamespace(parent=baseline), rt, dataset)
    screen_start = time.monotonic()
    packets = joint.source_io.packet_arrays(source, screen, dataset)
    inputs = {'clean': joint.source_io.unit_iq(packets),
              **joint.projection.screening_views(packets, screen, dataset, spawn)}
    ready = time.monotonic()
    views, capacity = readouts(model, baseline, teacher, inputs, batch)
    result = dict(status='SOURCE_SCREENED', dataset=dataset, code_commit=rt['code_commit'], packets=len(screen),
                  source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, passes=passes(views),
                  simulation_seconds=ready-screen_start, screening_seconds=time.monotonic()-ready,
                  views=views, low_urban_source_reference_capacity=capacity)
    joint.training.write_atomic(root / 'screen.json', result)
    print('UNIFIED_COMPLEX_DIRECTION_SOURCE_SCREENED', dataset, result['passes'], flush=True)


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
    dispatch = partial(gradients.joint.window_screen.dispatch, run=RUN, module=MODULE, gpus=GPUS)
    publish = partial(gradients.joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
