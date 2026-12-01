"""Fuse the frozen paths along an aligned direction constrained by the received IQ."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import real_dot
from experiments.pamf_lora_main import unified_anchor_corrector as corrector
from experiments.pamf_lora_main.data import VIEWS
from experiments.pamf_lora_main.unified_inherited_fusion import RAW_PRESERVATION_PROBABILITY, rms
from experiments.pamf_lora_main.unified_sync_gain_model import advance
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261201-phase1-unified-measurement-fusion-source-s2026120251-r01'
MODULE = 'experiments.pamf_lora_main.unified_measurement_fusion'
SCREEN_SEED = 2026120252
GPUS = {'lora': 1, 'wisig': 5}
prior, BATCH, joint = corrector.prior, corrector.BATCH, corrector.joint
read, write = prior.read, prior.write
MAX_SHIFT = 32
DOSES = (.05, .15)
MODES = ('anchor', 'physical_05', 'physical_15', 'fusion_05', 'fusion_15')


def aligned_innovation(anchor, other):
    correlation = torch.fft.ifft(torch.fft.fft(other) * torch.fft.fft(anchor).conj())
    shifts = torch.arange(-MAX_SHIFT, MAX_SHIFT+1, device=anchor.device)
    lag = shifts[correlation[:, shifts.remainder(anchor.shape[-1])].abs().argmax(1)]
    moved = advance(other, lag)
    positions = torch.arange(anchor.shape[-1], device=anchor.device) + lag[:, None]
    overlap = (positions >= 0) & (positions < anchor.shape[-1])
    reference = torch.where(overlap, anchor, 0)
    inner = (moved.conj() * reference).sum(-1, keepdim=True)
    secondary_power = moved.abs().square().sum(-1, keepdim=True).clamp_min(1.e-12)
    anchor_power = reference.abs().square().sum(-1, keepdim=True).clamp_min(1.e-12)
    coherence = (inner.abs() / (secondary_power*anchor_power).sqrt()).clamp(max=1)
    aligned = moved * (inner / secondary_power)
    component = (reference.conj() * aligned).sum(-1, keepdim=True) / anchor_power
    # Keep the anchor's overlapped complex scale and apply only the orthogonal part of the alternative.
    return aligned - reference*component, coherence, lag


def constrained_steps(context, residual, direction, anchor, reliability):
    projected = context.action(direction)
    cost = real_dot(projected, projected) + context.sigma / (SCALE**2) * real_dot(direction, direction)
    alpha = (real_dot(projected, residual) / cost.clamp_min(1.e-12)).clamp(0, 1)[:, None]
    safe_extent = reliability * rms(anchor) / rms(direction)
    return tuple(torch.minimum(alpha, cap*safe_extent)*direction for cap in DOSES)


class MeasurementFusion(nn.Module):
    def __init__(self, base, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected one of the two preselected source branches')
        self.base = base
        self.anchor = anchor

    def readouts(self, raw):
        parts, measurement = self.base.branches(raw, return_measurement=True)
        protected = self.base.gate(parts.features)[:, :1] >= RAW_PRESERVATION_PROBABILITY
        anchor = parts[self.anchor] / measurement.scale
        other = parts[3-self.anchor] / measurement.scale
        residual = measurement.normalized - measurement.action(anchor)
        physical = measurement.action.adjoint(residual)
        complementary, reliability, lag = aligned_innovation(anchor, other)
        direct = constrained_steps(measurement, residual, physical, anchor, 1.)
        coupled = constrained_steps(measurement, residual, complementary, anchor, reliability)
        outputs = ((anchor + delta)*measurement.scale for delta in (*direct, *coupled))
        protected_anchor = torch.where(protected, raw, parts[self.anchor])
        readouts = (protected_anchor, *(torch.where(protected, raw, value) for value in outputs))
        return readouts, reliability.flatten(), lag

    def forward(self, received, *, mode):
        index = MODES.index(mode)
        if received.ndim == 3 and received.shape[1:] == (2, 256) and received.dtype == torch.float32 and len(received):
            return pair(self.readouts(complex_iq(received))[0][index])
        if received.ndim == 2 and received.shape[1] == 8192 and received.dtype == torch.complex64 and len(received):
            return self.readouts(received)[0][index]
        raise ValueError('Expected native complex64 LoRa I/Q or FP32 WiSig I then Q')


@torch.no_grad()
def screen(model, teacher, inputs, side):
    results = {}
    for view in VIEWS:
        scores, edits, coherences, lags = [], [], [], []
        for x in inputs[view].split(BATCH[side]):
            outputs, coherence, lag = model.readouts(x)
            readouts = (*outputs, x) if view == 'clean' else outputs
            scores.append(prior.relative.predictions(teacher, *readouts))
            edits.append(torch.cat([rms(value - outputs[0])/rms(outputs[0]) for value in outputs[1:]], dim=1))
            coherences.append(coherence)
            lags.append(lag)
        decisions = torch.cat(scores)
        if view == 'clean':
            label = decisions[:, -1]
        hit = decisions[:, :len(MODES)] == label[:, None]
        reference, candidate = hit[:, :1], hit[:, 1:]
        dose = torch.cat(edits)
        if not bool((dose <= dose.new_tensor([*DOSES, *DOSES]) + 2.e-6).all()):
            raise ValueError('Fused source packet exceeded its waveform trust region')
        changes = {}
        for mode, good, bad, edit in zip(MODES[1:], (candidate & ~reference).sum(0).tolist(),
                                        (~candidate & reference).sum(0).tolist(), dose.unbind(1), strict=True):
            changes[mode] = dict(repaired=good, harmed=bad, net=good-bad, median_relative_rms=float(edit.median()))
        results[view] = dict(count=len(label), correct=dict(zip(MODES, hit.sum(0).tolist(), strict=True)),
                             paired=changes, median_coherence=float(torch.cat(coherences).median()),
                             median_absolute_lag=int(torch.cat(lags).abs().median()))
        print('UNIFIED_MEASUREMENT_FUSION_VIEW', side, view, len(label), flush=True)
    return results


def worker(runtime, side):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered source measurement fusion worker')
    started = time.monotonic()
    project = Path(rt['project'])
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, side)
    teacher = joint.source_teacher(rt, side)
    previous, parent, relative = prior.previous, prior.previous.parent, prior.relative
    base = previous.load_model(project, side, torch.device('cuda'))
    model = MeasurementFusion(base, prior.load_anchor(project, side)).eval().requires_grad_(False)
    sample = joint.source_io.unit_iq(joint.source_io.packet_arrays(source, np.asarray(ids)[:2], side))
    with torch.no_grad():
        native = pair(sample) if side == 'wisig' else sample
        expected, _, _ = model.readouts(sample)
        for mode, wanted in zip(MODES, expected, strict=True):
            output = model(native, mode=mode)
            if output.shape != native.shape or output.dtype != native.dtype:
                raise ValueError('Measurement fusion must preserve native I/Q')
            torch.testing.assert_close(complex_iq(output) if side == 'wisig' else output, wanted, rtol=0, atol=0)
        prior.relative.predictions(teacher, *expected)
    print('UNIFIED_MEASUREMENT_FUSION_NATIVE_SMOKE', side, 'PASS', flush=True)
    past = (parent.prior.SEED+1, parent.SEED+1, previous.SEED, previous.SEVEN_SEED,
            relative.SEED+1, prior.SCREEN_SEED, corrector.SEED+1)
    _, held = parent.prior.stages.previous.partition(np.asarray(ids), followup_seed=SCREEN_SEED, excluded_screens=past)
    packets = joint.source_io.packet_arrays(source, held, side)
    inputs = {'clean': joint.source_io.unit_iq(packets), **previous.seven_views(packets, held, side, spawn)}
    prepared = time.monotonic()
    evidence = screen(model, teacher, inputs, side)
    write(Path(rt['run_root']) / side / 'screen.json', dict(status='SOURCE_SCREENED', dataset=side,
          code_commit=rt['code_commit'], source_role='U_s', packets=len(held), screen_seed=SCREEN_SEED,
          optimizer_steps=0, source_tx_reads=0, source_v_reads=0, target_reads=0,
          anchor=relative.BRANCHES[model.anchor], views=evidence, preparation_seconds=prepared-started,
          prediction_seconds=time.monotonic()-prepared))


def candidate(evidence, mode):
    rows = {view: values['paired'][mode]['net'] for view, values in evidence.items()}
    six = sum(rows[view] for view in VIEWS[1:])
    passed = rows['clean'] >= 0 and rows['practical_low_urban'] >= 0 and six >= 2 and min(rows[v] for v in VIEWS[1:]) >= -2
    return dict(by_scene=rows, practical_net=six, passes=passed)


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    evidence = {side: read(root / side / 'screen.json') for side in GPUS}
    if any(row['status'] != 'SOURCE_SCREENED' or set(row['views']) != set(VIEWS) for row in evidence.values()):
        raise ValueError('Incomplete seven-scene paired source evidence')
    matrix = {mode: {side: candidate(row['views'], mode) for side, row in evidence.items()} for mode in MODES[1:]}
    eligible = [mode for mode in MODES[3:] if all(row['passes'] for row in matrix[mode].values())]
    def rank(mode):
        counts = [row['practical_net'] for row in matrix[mode].values()]
        return min(counts), sum(counts)
    chosen = max(eligible, key=rank, default=None)
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', source_pass=chosen is not None,
                                                         selected=chosen, matrix=matrix, target_reads=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker}[args.pop('action')](**args)
