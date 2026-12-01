"""Adapt the strongest native recovery path under paired practical impairments."""

import argparse
import copy
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main import unified_native_speed_probe as speed
from experiments.pamf_lora_main.data import VIEWS
from experiments.pamf_lora_main.unified_inherited_fusion import RAW_PRESERVATION_PROBABILITY, rms, route_iq
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_teacher_gradient_probe import smooth_margin
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261201-phase1-unified-native-deep-source-s2026120271-r01'
MODULE = 'experiments.pamf_lora_main.unified_native_deep_adaptation'
SEED, STEPS = 2026120271, 480
GPUS = {'lora': 7, 'wisig': 5}
BATCH, joint = speed.BATCH, speed.joint
read, write = speed.read, speed.write
PRACTICAL_PARTNER = (5, 3, 4, 1, 2, 0)
MODES = ('old_route', 'fixed_anchor', 'adapted', 'adapted_guard')


def strengthen_head(model, anchor):
    if anchor == 1:
        trainable = model.packet.gain
    elif anchor == 2:
        prior = model.physical.priors[-1]
        trainable = nn.ModuleList((prior.decode[-1], prior.out))
    else:
        raise ValueError('Expected one of the two source-selected strong branches')
    return trainable.requires_grad_(True)


def branch_waveform(model, values, anchor):
    if anchor == 1:
        return model.packet(values, static_band=True)[0]
    waveform, _, valid = model.physical.solve(values, reuse_innovation=True)
    if not bool(valid):
        raise FloatingPointError('Invalid native posterior state')
    return waveform


class UnifiedAdaptedFusion(nn.Module):
    def __init__(self, model, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected a source-selected recovery branch')
        self.model = model
        self.anchor = anchor

    def readouts(self, raw):
        branches, valid = self.model.accelerated_branches(raw)
        weights = self.model.gate(branches.features)
        if not bool(valid & torch.isfinite(weights).all()):
            raise FloatingPointError('Invalid adapted native branch')
        waveform = branches[self.anchor]
        keep = weights[:, :1] >= RAW_PRESERVATION_PROBABILITY
        return waveform, torch.where(keep, raw, waveform)

    def forward(self, received, *, protect):
        validate_native_iq(received)
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        waveform = self.readouts(raw)[int(protect)]
        return pair(waveform) if paired else waveform


def partner_observations(packets, ids, side, spawn, *, practical_partner=PRACTICAL_PARTNER):
    # Each base-fit observation is paired with the configured second scene.
    practical = VIEWS[1:]
    slots = [np.arange(i, len(ids), len(practical)) for i in range(len(practical))]
    chunks = [(rows, practical[other]) for indices, other in zip(slots, practical_partner, strict=True)
              for rows in np.array_split(indices, 2)]
    jobs = [(packets[rows], ids[rows], scene) for rows, scene in chunks]
    result = np.empty_like(packets)
    values = joint.window_screen.simulate_batches(jobs, side, spawn)
    for (rows, _), waveforms in zip(chunks, values, strict=True):
        result[rows] = waveforms
    return joint.as_complex(result)


@torch.no_grad()
def reference_views(model, teacher, first, second, anchor, batch):
    waveforms, logits = [], []
    for a, b in zip(first.split(batch), second.split(batch), strict=True):
        waves = branch_waveform(model, torch.cat((a, b)), anchor)
        scores = teacher(waves)
        if not bool(waves.isfinite().all() & scores.isfinite().all()):
            raise FloatingPointError('Invalid source reference predictions')
        waveforms.append(waves.unflatten(0, (2, len(a))))
        logits.append(scores.unflatten(0, (2, len(a))))
    return torch.cat(waveforms, dim=1), torch.cat(logits, dim=1)


def drift(observed, reference):
    change = (observed - reference).abs().square().mean(-1)
    return change / rms(reference).square().squeeze(-1)


def fit_objective(scores, fixed, label, updated, waveform, clean_updated, clean_reference):
    # Use the original restored logits for already-correct branches and clean pseudo-labels for corrections.
    expected = fixed.argmax(-1) == label[None]
    margin = smooth_margin(scores.flatten(0, 1), label.repeat(2)).reshape_as(expected)
    repair = F.softplus(.5 - margin)
    soft = (fixed / 2).softmax(-1)
    preserve = F.kl_div((scores/2).log_softmax(-1), soft, reduction='none').sum(-1) * 4
    recognition = torch.where(expected, 2 * preserve, repair)
    penalties = recognition + .10 * drift(updated, waveform) / (.05 ** 2)
    mixed_robust_risk = .5 * penalties.mean(0) + .5 * penalties.amax(0)
    return mixed_robust_risk.mean() + .25 * drift(clean_updated, clean_reference).mean() / (.05 ** 2)


@torch.no_grad()
def screen(model, fixed, teacher, inputs, side):
    results = {}
    for view in VIEWS:
        scores = []
        for raw in inputs[view].split(BATCH[side]):
            original = fixed.branches(raw)
            old, _ = route_iq(*original[:3], fixed.gate(original.features), 'raw_protection')
            matched_anchor = branch_waveform(fixed, raw, model.anchor)
            adapted = model.readouts(raw)
            waves = (old, matched_anchor, *adapted)
            if view == 'clean':
                waves = (*waves, raw)
            scores.append(speed.last.prior.relative.predictions(teacher, *waves))
        evaluated = torch.cat(scores)
        if view == 'clean':
            labels = evaluated[:, -1]
        correct = evaluated[:, :len(MODES)] == labels[:, None]
        compare = {}
        for name, values in zip(MODES[2:], correct[:, 2:].unbind(1), strict=True):
            comparisons = {}
            for target, ref in zip(MODES[:2], correct[:, :2].unbind(1), strict=True):
                repair = int((values & ~ref).sum())
                harm = int((ref & ~values).sum())
                comparisons[target] = dict(repaired=repair, harmed=harm, net=repair-harm)
            compare[name] = comparisons
        results[view] = dict(count=len(labels), correct=dict(zip(MODES, correct.sum(0).tolist(), strict=True)),
                             paired=compare)
        print('UNIFIED_DEEP_SOURCE_VIEW', side, view, len(labels), flush=True)
    return results


def selection_row(views, mode):
    delta = {view: result['paired'][mode]['fixed_anchor']['net'] for view, result in views.items()}
    six = sum(delta[view] for view in VIEWS[1:])
    eligible = delta['clean'] >= 0 and delta['practical_low_urban'] >= 0 and six >= 2 and min(delta[v] for v in VIEWS[1:]) >= -2
    return dict(by_scene=delta, practical_net=six, passes=eligible)


def worker(runtime, side):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected a registered native paired adaptation worker')
    start = time.monotonic()
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, side)
    last = speed.last
    prior, previous = last.prior, last.prior.previous
    parent, relative = previous.parent, prior.relative
    past = (parent.prior.SEED+1, parent.SEED+1, previous.SEED, previous.SEVEN_SEED,
            relative.SEED+1, prior.SCREEN_SEED, last.corrector.SEED+1, last.SCREEN_SEED, speed.SEED)
    fit, held = parent.prior.stages.previous.partition(np.asarray(ids), followup_seed=SEED+1, excluded_screens=past)
    project, device = Path(rt['project']), torch.device('cuda')
    clean, first, clean_logits, received_logits = parent.cache.load_fit(rt, side, fit, device)
    fixed = previous.load_model(project, side, device)
    anchor = prior.load_anchor(project, side)
    updated = copy.deepcopy(fixed)
    trainable = strengthen_head(updated, anchor)
    model = UnifiedAdaptedFusion(updated, anchor)
    teacher, batch = joint.source_teacher(rt, side), BATCH[side]
    with torch.no_grad():
        raw = first[:batch]
        old = fixed.branches(raw)[anchor]
        expected = branch_waveform(updated, raw, anchor)
        torch.testing.assert_close(old, expected, rtol=5.e-4, atol=2.e-4)
        native = pair(raw) if side == 'wisig' else raw
        output = model(native, protect=False)
        if output.shape != native.shape or output.dtype != native.dtype:
            raise ValueError('Adapted output differs from native reference')
        head = teacher(torch.cat((clean[:batch], raw)))
        torch.testing.assert_close(head, torch.cat((clean_logits[:batch], received_logits[:batch])), rtol=1.e-5, atol=1.e-5)
    print('UNIFIED_DEEP_NATIVE_SMOKE', side, 'PASS', flush=True)
    del received_logits
    packets = joint.source_io.packet_arrays(source, fit, side)
    second = partner_observations(packets, fit, side, spawn)
    generated = time.monotonic()
    waveforms, fixed_logits = reference_views(fixed, teacher, first, second, anchor, batch)
    labels = clean_logits.argmax(1)
    clean_panel = clean[::5].contiguous()
    with torch.no_grad():
        fixed_clean = torch.cat([branch_waveform(fixed, sample, anchor) for sample in clean_panel.split(batch)])
    del clean, clean_logits, packets
    ready = time.monotonic()
    trainable_count = sum(parameter.numel() for parameter in trainable.parameters())

    def loss(indices):
        panel = indices % len(clean_panel)
        inputs = torch.cat((first[indices], second[indices], clean_panel[panel]))
        predictions = branch_waveform(updated, inputs, anchor)
        a, b, clean_updated = predictions.chunk(3)
        outcomes = teacher(torch.cat((a, b))).unflatten(0, (2, len(indices)))
        return fit_objective(outcomes, fixed_logits[:, indices], labels[indices], torch.stack((a, b)),
                             waveforms[:, indices], clean_updated, fixed_clean[panel])

    joint.optimizer.train_steps(trainable, loss, device, size=len(fit), batch=batch, steps=STEPS,
                                seed=SEED, lr=.0003, label='paired-native-terminal', dataset=side)
    torch.cuda.synchronize()
    fitted = time.monotonic()
    model.eval().requires_grad_(False)
    del first, second, waveforms, fixed_clean
    folder = Path(rt['run_root']) / side
    proof = dict(status='SOURCE_FROZEN', dataset=side, code_commit=rt['code_commit'], parent=parent.RUN,
          parent_code_commit=previous.PARENT_COMMIT, anchor_index=anchor, anchor=relative.BRANCHES[anchor],
          fit_packets=len(fit), clean_preservation_packets=len(clean_panel), paired_observed_views=2,
          steps=STEPS, seed=SEED, trainable_parameters=trainable_count, source_role='U_s',
          source_tx_reads=0, source_v_reads=0, target_reads=0, reader_updated=False,
          data_preparation_seconds=generated-start, reference_seconds=ready-generated, fit_seconds=fitted-ready)
    with (folder / 'model.pt').open('xb') as stream:
        torch.save(dict(proof=proof, model=updated.state_dict()), stream)
    write(folder / 'fit.json', proof)
    panel = joint.source_io.packet_arrays(source, held, side)
    views = {'clean': joint.source_io.unit_iq(panel), **previous.seven_views(panel, held, side, spawn)}
    observed = time.monotonic()
    evidence = screen(model, fixed, teacher, views, side)
    write(folder / 'screen.json', dict(status='SOURCE_SCREENED', dataset=side, code_commit=rt['code_commit'],
          packets=len(held), screen_seed=SEED+1, source_role='U_s', source_tx_reads=0, source_v_reads=0,
          target_reads=0, views=evidence, simulation_seconds=observed-fitted, prediction_seconds=time.monotonic()-observed))


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    results = {side: read(root / side / 'screen.json') for side in GPUS}
    if any(r['status'] != 'SOURCE_SCREENED' or set(r['views']) != set(VIEWS) for r in results.values()):
        raise ValueError('Missing source-only native adaptation evidence')
    matrix = {mode: {side: selection_row(row['views'], mode) for side, row in results.items()} for mode in MODES[2:]}
    qualified = [mode for mode, rows in matrix.items() if all(x['passes'] for x in rows.values())]
    def stronger(mode):
        values = [row['practical_net'] for row in matrix[mode].values()]
        return min(values), sum(values)
    choice = max(qualified, key=stronger, default=None)
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', source_pass=choice is not None,
                                                         selected=choice, matrix=matrix, target_reads=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        cmd = sub.add_parser(name)
        cmd.add_argument('runtime', type=Path)
        if name == 'worker':
            cmd.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker}[args.pop('action')](**args)
