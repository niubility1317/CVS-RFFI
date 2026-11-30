"""Check branch parity, then fit an IQ-only fusion on fixed source observations."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_packet_anchor_screen as prior
from experiments.pamf_lora_main.dura_real_gain_fit import (
    LORA_ACTION, LORA_GAIN, WISIG_PACKET, WISIG_PARENT, load_wisig_packet, lora_prior, wisig_packet_prior,
    wisig_reference,
)
from experiments.pamf_lora_main.dura_real_gain_run import RUN as REAL_GAIN_RUN
from experiments.pamf_lora_main.dura_real_gain_screen import load_gain
from experiments.pamf_lora_main.unified_inherited_fusion import Branches, UnifiedInheritedFusion, rms
from experiments.pamf_restoration.models import complex_iq, pair


MODULE = 'experiments.pamf_lora_main.unified_inherited_fusion_screen'
RUN = '20261201-phase1-unified-inherited-fusion-source-s2026120171-r02'
SEED = 2026120171
STEPS = (600, 160)
GPUS, BATCH, joint, cache = prior.GPUS, prior.BATCH, prior.joint, prior.cache
LABELS = ('raw', 'local', 'posterior', 'restored', 'hard_choice')


@torch.no_grad()
def initialize(model, runtime, side, source, ids, sample):
    project = Path(runtime['project'])
    if side == 'lora':
        original_source, contract, local = lora_prior(project)
        from experiments.pamf_lora_main import w24_native_training as native

        if len(original_source) != len(source) or contract['counts']['U_s'] != len(ids):
            raise ValueError('Expected the registered LoRa physical source for both paths')
        packet_state = {k: v for k, v in local.core.state_dict().items() if not k.startswith('innovation.')}
        model.packet.gain.load_state_dict(local.core.innovation.state_dict(), strict=True)
        model.packet.reference_phase.copy_(local.tracker.reference.chirp)
        model.packet.use_calibrated_frame.fill_(True)
        physical = native.dura_model(project / 'runs' / LORA_ACTION, contract, sample.device).eval().requires_grad_(False)
        model.physical.scale_exponent.fill_(1.)
        coarse, estimator, priors = physical.coarse, physical.estimator, physical.priors
        target_local, target_physical = local(sample), physical(sample)
        references = [LORA_GAIN, LORA_ACTION]
    else:
        _, original_ids, physical = wisig_reference(project, runtime['frozen_sources'])
        if not np.array_equal(np.asarray(original_ids), np.asarray(ids)):
            raise ValueError('Expected the registered WiSig physical source for both paths')
        local = load_wisig_packet(project)
        packet_state = local.state_dict()
        position = packet_state['temporal_position']
        count = model.packet.anchor.temporal_position.shape[0]
        if count % len(position):
            raise ValueError('Cannot expand registered positional rows uniformly')
        packet_state['temporal_position'] = position.repeat_interleave(count // len(position), dim=0)
        gain = load_gain(project / 'runs' / REAL_GAIN_RUN, 'wisig', real=True)
        model.packet.gain.gain.load_state_dict(gain.net.state_dict(), strict=True)
        model.packet.scale_exponent.fill_(1.)
        scale = rms(sample)
        observed, estimate, segment_scale = wisig_packet_prior(local, sample / scale)
        target_local = ((estimate + gain(observed, estimate)) * segment_scale).flatten(-2) * scale
        target_physical = complex_iq(physical(pair(sample)))
        model.physical.variance_from_minimum.fill_(True)
        coarse, estimator, priors = physical.frozen.coarse, physical.frozen.estimator, physical.prior
        references = [WISIG_PACKET, REAL_GAIN_RUN, WISIG_PARENT]
    model.packet.anchor.load_state_dict(packet_state, strict=True)
    model.physical.coarse.load_state_dict(coarse.state_dict(), strict=True)
    model.physical.estimator.load_state_dict(estimator.state_dict(), strict=True)
    model.physical.priors.load_state_dict(priors.state_dict(), strict=True)
    model.packet.eval().requires_grad_(False)
    model.physical.eval().requires_grad_(False)
    _, left, right, _ = checked_forward(model, sample, side)
    differences = {}
    for key, actual, expected in (('local', left, target_local), ('posterior', right, target_physical)):
        try:
            torch.testing.assert_close(actual, expected, rtol=2.e-5, atol=3.e-6)
        except AssertionError as error:
            raise ValueError(f'{side} {key} no-query reference parity failed') from error
        differences[key] = float((actual - expected).abs().amax())
    return dict(references=references, max_iq_difference=differences)


@torch.no_grad()
def checked_forward(model, raw, side):
    if raw.ndim != 2 or raw.dtype != torch.complex64 or raw.shape[-1] != cache.PACKET_SIZE[side]:
        raise ValueError('Unexpected source packet grid')
    paired = side == 'wisig'
    presented = pair(raw) if paired else raw
    *outputs, weights = model(presented, return_parts=True)
    if any(o.shape != presented.shape or o.dtype != presented.dtype for o in outputs):
        raise ValueError('Output differed from the reference I/Q layout')
    if not all(bool(o.isfinite().all()) for o in (*outputs, weights)):
        raise FloatingPointError('Nonfinite native restored output')
    values = tuple(complex_iq(o) for o in outputs) if paired else outputs
    return (*values, weights)


@torch.no_grad()
def prepare(model, data, batch):
    parts = (model.branches(x) for x in data.split(batch))
    return Branches(*(torch.cat(items) for items in zip(*parts, strict=True)))


def rows(branches, indices):
    return Branches(*(value[indices] for value in branches))


@torch.no_grad()
def priorities(scores, reference):
    label = reference.argmax(1)
    index = label[:, None, None].expand(-1, 3, 1)
    score = scores.gather(2, index).squeeze(2)
    alternative = scores.scatter(2, index, -torch.inf).amax(2)
    exact = scores.argmax(2) == label[:, None]
    utility = exact.float() + .25 * (score - alternative).tanh()
    utility[:, 0] += .05 * exact[:, 0]
    return (8. * utility).softmax(1)


@torch.no_grad()
def screen(model, teacher, inputs, batch, side):
    decision, mixtures = {}, {}
    for scene, wave in inputs.items():
        found, weights = [], []
        for raw in wave.split(batch):
            full, local, posterior, route = checked_forward(model, raw, side)
            hard = torch.stack((raw, local, posterior), dim=1)[torch.arange(len(raw), device=raw.device), route.argmax(1)]
            logits = teacher(torch.cat((raw, local, posterior, full, hard)))
            if not bool(logits.isfinite().all()):
                raise FloatingPointError('Nonfinite source decisions')
            found.append(logits.argmax(1).reshape(len(LABELS), len(raw)).t())
            weights.append(route)
        decision[scene], mixtures[scene] = torch.cat(found), torch.cat(weights)
    clean = decision['clean'][:, 0]
    result = {}
    for scene, decisions in decision.items():
        hit = decisions == clean[:, None]
        weights = mixtures[scene]
        result[scene] = dict(candidates={key: joint.metrics.counts(hit[:, 0], value)
                                         for key, value in zip(LABELS, hit.unbind(1), strict=True)},
                             attainable=joint.metrics.counts(hit[:, 0], hit[:, :3].any(1)),
                             branch_mean_weights=weights.mean(0).tolist(),
                             largest_weights=weights.argmax(1).bincount(minlength=3).tolist())
    return result


def worker(runtime, side):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered source fusion worker')
    started = time.monotonic()
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, side)
    fit, held = prior.stages.previous.partition(np.asarray(ids), followup_seed=SEED + 1,
                                                excluded_screens=(prior.SEED + 1,))
    device, batch = torch.device('cuda'), BATCH[side]
    clean, raw, clean_logits, raw_logits = cache.load_fit(rt, side, fit, device)
    teacher = joint.source_teacher(rt, side)
    torch.manual_seed(SEED)
    model = UnifiedInheritedFusion().to(device)
    parity = initialize(model, rt, side, source, ids, raw[:batch])
    with torch.no_grad():
        _, rechecked = teacher(torch.cat((clean[:batch], raw[:batch]))).chunk(2)
        torch.testing.assert_close(rechecked, raw_logits[:batch], rtol=1.e-5, atol=1.e-5)
        print('UNIFIED_INHERITED_FUSION_REAL_SOURCE_SMOKE', side, 'PASS', flush=True)
        practical, intact = (prepare(model, x, batch) for x in (raw, clean[::5]))
        reference_scores = [torch.cat([teacher(part) for part in view.split(batch)])
                            for view in (practical.local, practical.posterior)]
        scores = torch.stack((raw_logits, *reference_scores), dim=1)
        soft = priorities(scores, clean_logits)
        if not all(bool(x.isfinite().all()) for x in (practical.features, intact.features, scores, soft)):
            raise FloatingPointError('Nonfinite cached source branches')
        features = torch.cat((practical.features, intact.features))
        model.gate.center.copy_(features.mean(0))
        model.gate.spread.copy_(features.std(0, unbiased=False).clamp_min(1.e-3))
    prepared = time.monotonic()
    class_target = (clean_logits/2).softmax(1)

    def loss(indices, *, guidance=False):
        selected = rows(practical, indices)
        fused, weight = model.fuse(selected)
        safe = model.gate(intact.features[indices % len(intact.raw)])
        value = -(soft[indices] * weight.clamp_min(1.e-8).log()).sum(1).mean()
        value = value - .35 * safe[:, 0].clamp_min(1.e-8).log().mean()
        if guidance:
            logits = teacher(fused)
            value = value + .65 * F.kl_div((logits/2).log_softmax(1), class_target[indices], reduction='batchmean')
        return value

    joint.optimizer.train_steps(model.gate, loss, device, size=len(fit), batch=batch, steps=STEPS[0], seed=SEED,
                                lr=.0015, label='inherited-fusion-weights', dataset=side)
    torch.cuda.synchronize()
    calibrated = time.monotonic()
    joint.optimizer.train_steps(model.gate, partial(loss, guidance=True), device, size=len(fit), batch=batch,
                                steps=STEPS[1], seed=SEED+1, lr=.00035, label='inherited-fusion-judgment', dataset=side)
    torch.cuda.synchronize()
    trained = time.monotonic()
    model.eval().requires_grad_(False)
    folder = Path(rt['run_root']) / side
    proof = dict(status='SOURCE_FROZEN', dataset=side, architecture=type(model).__name__, code_commit=rt['code_commit'],
                 model_seed=SEED, steps=sum(STEPS), stage_steps=list(STEPS), fit_source_u=len(fit), batch=batch,
                 clean_fit=len(intact.raw), parameters=sum(p.numel() for p in model.parameters()),
                 fitted_parameters=sum(p.numel() for p in model.gate.parameters()), frozen_branches=True,
                 inheritance=parity, source_tx_reads=0, source_v_reads=0, target_reads=0, recognizer_trained=False,
                 preparation_seconds=prepared-started, gate_seconds=calibrated-prepared,
                 guidance_seconds=trained-calibrated, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (folder / 'model.pt').open('xb') as stream:
        torch.save(dict(proof=proof, model=model.state_dict()), stream)
    joint.training.write_atomic(folder / 'fit.json', proof)
    packets = joint.source_io.packet_arrays(source, held, side)
    views = {'clean': joint.source_io.unit_iq(packets), **joint.projection.screening_views(packets, held, side, spawn)}
    synthesized = time.monotonic()
    metrics = screen(model, teacher, views, batch, side)
    result = dict(status='SOURCE_SCREENED', dataset=side, code_commit=rt['code_commit'], packets=len(held),
                  source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, views=metrics,
                  passes=prior.stages.previous.passes(metrics), simulation_seconds=synthesized-trained,
                  scoring_seconds=time.monotonic()-synthesized)
    joint.training.write_atomic(folder / 'screen.json', result)
    print('UNIFIED_INHERITED_FUSION_SOURCE_SCREENED', side, result['passes'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        arg = commands.add_parser(name)
        arg.add_argument('runtime', type=Path)
        if name == 'worker':
            arg.add_argument('side', choices=tuple(GPUS))
    pub = commands.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + name, type=Path, required=True)
    opts = vars(parser.parse_args())
    action = opts.pop('action')
    dispatch = partial(joint.window_screen.dispatch, run=RUN, module=MODULE, gpus=GPUS)
    publish = partial(joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**opts)
