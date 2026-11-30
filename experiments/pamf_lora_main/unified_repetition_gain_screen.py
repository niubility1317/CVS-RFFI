"""Compare matched phase-preserving gain heads with and without repetition cues."""

import argparse
from copy import deepcopy
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_replica_coherence_screen as previous
from experiments.pamf_lora_main.unified_repetition_gain_model import BAND, GainBasis, UnifiedRepetitionGainRestorer
from experiments.pamf_lora_main.unified_window_restorer import window_spectrum


MODULE = 'experiments.pamf_lora_main.unified_repetition_gain_screen'
RUN = '20261130-phase1-unified-repetition-gain-source-s2026113327-r01'
SEED, STEPS = 2026113327, 480
BATCH, GPUS = previous.BATCH, previous.GPUS
ARMS = ('control', 'guided')
READOUTS = ('raw', 'parent', *ARMS)


def partition(ids):
    joint = previous.joint
    fit, used = joint.previous.fit_and_used(ids)
    _, continuous_panel = joint.previous.partition(ids)
    _, joint_panel = joint.partition(ids)
    _, replica_panel = previous.partition(ids)
    excluded = np.concatenate((used, continuous_panel, joint_panel, replica_panel))
    unused = ids[~np.isin(ids, excluded)]
    return fit, np.random.default_rng(SEED + 1).choice(unused, joint.projection.COUNT, replace=False)


@torch.no_grad()
def cache_basis(model, packets, batch):
    parts = [model.prepare(chunk) for chunk in packets.split(batch)]
    return GainBasis(*(torch.cat(values) for values in zip(*parts, strict=True)))


def envelope(power):
    average = power.mean(dim=-2)
    return ((average + .01) / (average.mean(dim=1, keepdim=True) + .01)).log()


@torch.no_grad()
def clean_envelope(model, packets, batch):
    window = model.parent.spectral.window
    result = []
    for chunk in packets.split(batch):
        scale = chunk.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
        power = window_spectrum(chunk / scale, window).abs().square().unflatten(-1, (-1, BAND)).mean(-1)
        result.append(envelope(power))
    return torch.cat(result)


def fit_objective(model, control, teacher, practical, clean, expected, pseudo, baseline_margin, keep, clean_target):
    corrected = [model.correct(practical, control, use_repetition=False),
                 model.correct(practical, model.head, use_repetition=True)]
    logits = teacher(torch.cat([wave for wave, _ in corrected])).split(len(pseudo))
    losses = []
    for head, guided, prediction, (_, gain_edit) in zip((control, model.head), (False, True), logits, corrected, strict=True):
        clean_edit = model.gains(clean.features, head, use_repetition=guided)
        kl = F.kl_div(prediction.log_softmax(-1), expected, reduction='none').sum(-1)
        missed = (baseline_margin - previous.margin(prediction, pseudo)).relu()
        gain_power = practical.power * (1 + gain_edit).square()
        spectral_error = F.smooth_l1_loss(envelope(gain_power), clean_target)
        protect = gain_edit.square().mean(dim=(1, 2))
        losses.append((((kl + .4 * missed) * (1 + .5 * keep)).mean()
                       + .10 * spectral_error + .20 * clean_edit.square().mean() + .05 * (protect * keep).mean()))
    return sum(losses)


@torch.no_grad()
def readouts(model, control, teacher, views, batch):
    decisions, summaries = {}, {}
    for name, iq in views.items():
        predictions, gains, periods, differences = [], [], [], []
        for packet in iq.split(batch):
            basis = model.prepare(packet)
            blind, blind_gain = model.correct(basis, control, use_repetition=False)
            guided, guided_gain = model.correct(basis, model.head, use_repetition=True)
            logits = teacher(torch.cat((packet, basis.anchor, blind, guided)))
            if not bool(logits.isfinite().all()):
                raise FloatingPointError('Nonfinite guided gain readout')
            predictions.append(logits.argmax(1).unflatten(0, (len(READOUTS), len(packet))).transpose(0, 1))
            gains.append(torch.stack((blind_gain.abs().mean((1, 2)), guided_gain.abs().mean((1, 2))), dim=1))
            periods.append(basis.period)
            differences.append(basis.features[:, 8].expm1().mean((1, 2)))
        decisions[name] = torch.cat(predictions)
        counts = torch.cat(periods).bincount()
        common = int(counts.argmax())
        summaries[name] = dict(period=dict(most_frequent=common, packets=int(counts[common])),
                               median_relative_difference_power=float(torch.cat(differences).median()),
                               median_absolute_gain=dict(zip(ARMS, torch.cat(gains).median(dim=0).values.tolist(), strict=True)))
    reference = decisions['clean'][:, 0]
    summary = {}
    for name, prediction in decisions.items():
        matched = prediction == reference[:, None]
        raw = matched[:, 0]
        summary[name] = dict(candidates={key: previous.joint.metrics.counts(raw, column)
                                         for key, column in zip(READOUTS, matched.unbind(1), strict=True)},
                             guided_vs_control=previous.joint.metrics.counts(matched[:, 2], matched[:, 3]),
                             candidate_oracle=previous.joint.metrics.counts(raw, matched.any(1)), **summaries[name])
    return summary


def passes(views, arm):
    def net(name):
        row = views[name]['candidates'][arm]
        return row['recovered'] - row['lost']
    return net('practical_low_urban') >= 6 and net('practical_high') >= 0 and net('clean') >= -2


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered matched-head worker')
    started = time.monotonic()
    joint = previous.joint
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, dataset)
    fit, screen = partition(np.asarray(ids))
    device = torch.device('cuda')
    torch.empty(1, device=device)
    torch.cuda.synchronize()
    begin_cache = time.monotonic()
    clean, practical, clean_logits, raw_logits = previous.fit_cache.load_fit(rt, dataset, fit, device)
    torch.cuda.synchronize()
    loaded = time.monotonic()
    torch.manual_seed(SEED)
    model = UnifiedRepetitionGainRestorer().to(device)
    previous.load_parent(model, rt, dataset)
    control = deepcopy(model.head)
    heads = nn.ModuleList((control, model.head))
    teacher = joint.source_teacher(rt, dataset)
    batch = BATCH[dataset]
    pseudo = clean_logits.argmax(1)
    keep = pseudo == raw_logits.argmax(1)
    expected = torch.where(keep[:, None], raw_logits, clean_logits).softmax(1)
    minimum = torch.where(keep, previous.margin(raw_logits, pseudo).clamp(max=.5), .5)
    received_basis, clean_basis = (cache_basis(model, data, batch) for data in (practical, clean))
    clean_target = clean_envelope(model, clean, batch)
    torch.cuda.synchronize()
    train_start = time.monotonic()

    def loss(rows):
        damaged = GainBasis(*(field[rows] for field in received_basis))
        intact = GainBasis(*(field[rows] for field in clean_basis))
        return fit_objective(model, control, teacher, damaged, intact, expected[rows], pseudo[rows],
                             minimum[rows], keep[rows], clean_target[rows])

    joint.optimizer.train_steps(heads, loss, device, size=len(fit), batch=batch, steps=STEPS,
                                seed=SEED, lr=.0008, label='repetition-gain', dataset=dataset,
                                clip_modules=(control, model.head))
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    control.eval().requires_grad_(False)
    root = Path(rt['run_root']) / dataset
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=rt['code_commit'], seed=SEED,
                 architecture=type(model).__name__, parameters=sum(p.numel() for p in model.parameters()),
                 trained_parameters_per_arm=sum(p.numel() for p in model.head.parameters()),
                 fit_source_u=len(fit), steps=STEPS, batch=batch, cache_run=previous.fit_cache.RUN,
                 parent_run=joint.RUN, parent_commit=previous.PARENT_COMMIT, source_tx_reads=0, source_v_reads=0,
                 target_reads=0, recognizer_trained=False, cache_read_seconds=loaded-begin_cache,
                 preparation_seconds=train_start-started, training_seconds=time.monotonic()-train_start,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root / 'model.pt').open('xb') as stream:
        torch.save(dict(proof=proof, model=model.state_dict(), control=control.state_dict()), stream)
    joint.training.write_atomic(root / 'fit.json', proof)

    started = time.monotonic()
    packets = joint.source_io.packet_arrays(source, screen, dataset)
    views = {'clean': joint.source_io.unit_iq(packets),
             **joint.projection.screening_views(packets, screen, dataset, spawn)}
    simulated = time.monotonic()
    summary = readouts(model, control, teacher, views, batch)
    result = dict(status='SOURCE_SCREENED', dataset=dataset, code_commit=rt['code_commit'], packets=len(screen),
                  source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, passes=passes(summary, 'guided'),
                  control_passes=passes(summary, 'control'), simulation_seconds=simulated-started,
                  screening_seconds=time.monotonic()-simulated, views=summary)
    joint.training.write_atomic(root / 'screen.json', result)
    print('UNIFIED_REPETITION_GAIN_SOURCE_SCREENED', dataset, result['passes'], result['control_passes'], flush=True)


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
    dispatch = partial(previous.joint.window_screen.dispatch, run=RUN, module=MODULE, gpus=GPUS)
    publish = partial(previous.joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
