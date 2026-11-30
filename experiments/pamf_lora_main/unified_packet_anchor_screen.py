"""Train one packet-context anchor against the qualified coarse source references."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_reference_stage_probe as stages
from experiments.pamf_lora_main.unified_packet_anchor import AnchorInput, UnifiedPacketAnchor
from experiments.pamf_restoration.models import complex_iq, pair


MODULE = 'experiments.pamf_lora_main.unified_packet_anchor_screen'
RUN = '20261201-phase1-unified-packet-anchor-source-s2026120161-r01'
SEED = 2026120161
STEPS = (800, 240)
GPUS, BATCH, joint = stages.GPUS, stages.BATCH, stages.joint
cache = stages.previous.physical.fit


def anchor_reference(runtime, dataset, source, ids):
    project = Path(runtime['project'])
    if dataset == 'lora':
        original, contract, model = stages.lora_prior(project)
        if len(original) != len(source) or contract['counts']['U_s'] != len(ids):
            raise ValueError('Expected the registered LoRa anchor source')
        return partial(model, coarse_only=True), None
    _, registered, model = stages.wisig_reference(project, runtime['frozen_sources'])
    if not np.array_equal(np.asarray(registered), np.asarray(ids)):
        raise ValueError('Expected the registered WiSig anchor source')
    return (lambda raw: complex_iq(model.frozen.coarse(pair(raw))),
            lambda raw: complex_iq(model.stage_outputs(pair(raw))[-1]))


@torch.no_grad()
def prepare(model, signal, batch):
    parts = (model.prepare(raw) for raw in signal.split(batch))
    return AnchorInput(*(torch.cat(fields) for fields in zip(*parts, strict=True)))


@torch.no_grad()
def fit_targets(raw, frozen, frozen_scores, raw_scores, clean_scores):
    truth = clean_scores.argmax(1)
    base_correct = raw_scores.argmax(1) == truth
    ref_correct = frozen_scores.argmax(1) == truth
    retain = base_correct & ~ref_correct
    preferred = torch.where(retain[:, None], raw, frozen)
    soft = torch.where(retain[:, None], raw_scores, torch.where(ref_correct[:, None], frozen_scores, clean_scores))
    weight = torch.where(base_correct, 1., torch.where(ref_correct, 1.5, .7))
    return preferred, (soft/2).softmax(1), weight, int(retain.sum())


def loss_at(model, practical, clean, target, weight):
    signal = AnchorInput(*(torch.cat((a, b)) for a, b in zip(practical, clean, strict=True)))
    full, spectral = (value.chunk(2) for value in model.restore(signal))
    restored, safe = full
    proposed, clean_proposed = spectral
    power = practical.scale.square().squeeze(-1)
    fidelity = ((restored-target).abs().square().mean(1) + .2*(proposed-target).abs().square().mean(1)) / power
    target_psd = torch.fft.fft(target / practical.scale, norm='ortho').abs().square().log1p()
    output_psd = torch.fft.fft(restored / practical.scale, norm='ortho').abs().square().log1p()
    frequency = F.smooth_l1_loss(output_psd, target_psd, reduction='none').mean(1)
    identity = ((safe-clean.received).abs().square().mean(1)
                + .2*(clean_proposed-clean.received).abs().square().mean(1)) / clean.scale.square().squeeze(-1)
    return ((fidelity + .15*frequency)*weight).mean() + 1.5*identity.mean(), restored


@torch.no_grad()
def reference_forward(model, raw, dataset):
    if raw.dtype != torch.complex64 or raw.ndim != 2 or raw.shape[1] != cache.PACKET_SIZE[dataset]:
        raise ValueError('Unexpected native source grid')
    paired = dataset == 'wisig'
    received = pair(raw) if paired else raw
    restored, spectral = model(received, return_spectral=True)
    if any(x.dtype != received.dtype or x.shape != received.shape for x in (restored, spectral)):
        raise ValueError('Recovery differs from the corresponding reference IQ interface')
    return (complex_iq(restored), complex_iq(spectral)) if paired else (restored, spectral)


@torch.no_grad()
def screen(model, anchor, recognizer, views, batch, dataset):
    keys = ('raw', 'spectral', 'restored', 'reference_anchor')
    decisions, levels = {}, {}
    for scene, items in views.items():
        outputs, edits = [], []
        for raw in items.split(batch):
            restored, spectral = reference_forward(model, raw, dataset)
            scores = recognizer(torch.cat((raw, spectral, restored, anchor(raw))))
            if not bool(scores.isfinite().all()):
                raise FloatingPointError('Nonfinite source screen readout')
            outputs.append(scores.argmax(1).reshape(len(keys), len(raw)).t())
            edits.append((stages.previous.rms(restored-raw) / stages.previous.rms(raw)).squeeze(1))
        decisions[scene] = torch.cat(outputs)
        levels[scene] = float(torch.cat(edits).median())
    clean = decisions['clean'][:, 0]
    metrics = {}
    for scene, items in decisions.items():
        hits = items == clean[:, None]
        metrics[scene] = dict(candidates={label: joint.metrics.counts(hits[:, 0], hit)
                                         for label, hit in zip(keys, hits.unbind(1), strict=True)},
                              median_relative_edit=levels[scene])
    return metrics


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered packet-anchor worker')
    started = time.monotonic()
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, dataset)
    fit, held = stages.previous.partition(np.asarray(ids), followup_seed=SEED + 1)
    device = torch.device('cuda')
    batch = BATCH[dataset]
    clean, raw, clean_scores, raw_scores = cache.load_fit(rt, dataset, fit, device)
    anchor, compare_anchor = anchor_reference(rt, dataset, source, ids)
    teacher = joint.source_teacher(rt, dataset)
    torch.manual_seed(SEED)
    model = UnifiedPacketAnchor().to(device)
    with torch.no_grad():
        sample = raw[:batch]
        ref = anchor(sample)
        if ref.shape != sample.shape or ref.dtype != sample.dtype or not bool(ref.isfinite().all()):
            raise ValueError('Expected real-source native reference anchor')
        if compare_anchor is not None:
            torch.testing.assert_close(ref, compare_anchor(sample), rtol=0, atol=0)
        _, observed_scores = teacher(torch.cat((clean[:batch], sample))).chunk(2)
        torch.testing.assert_close(observed_scores, raw_scores[:batch], rtol=1.e-5, atol=1.e-5)
        restored, _ = reference_forward(model, sample, dataset)
        if not torch.equal(restored, sample):
            raise ValueError('Packet anchor must initialize as exact identity')
        print('UNIFIED_PACKET_ANCHOR_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
        frozen = torch.cat([anchor(x) for x in raw.split(batch)])
        reference_scores = torch.cat([teacher(x) for x in frozen.split(batch)])
        if not all(bool(x.isfinite().all()) for x in (frozen, reference_scores)):
            raise FloatingPointError('Nonfinite source anchor reference')
        target, distribution, weight, preserved = fit_targets(raw, frozen, reference_scores, raw_scores, clean_scores)
    fixed, intact = (prepare(model, tensor, batch) for tensor in (raw, clean))
    prep = time.monotonic()

    def loss(index, *, guided=False):
        inputs = AnchorInput(*(state[index] for state in fixed))
        retain = AnchorInput(*(state[index] for state in intact))
        risk, iq = loss_at(model, inputs, retain, target[index], weight[index])
        if guided:
            risk = risk + .2 * F.kl_div((teacher(iq)/2).log_softmax(1), distribution[index], reduction='batchmean')
        return risk

    joint.optimizer.train_steps(model, loss, device, size=len(fit), batch=batch, steps=STEPS[0], seed=SEED,
                                lr=.0006, label='packet-anchor-waveform', dataset=dataset)
    torch.cuda.synchronize()
    distilled = time.monotonic()
    joint.optimizer.train_steps(model, partial(loss, guided=True), device, size=len(fit), batch=batch, steps=STEPS[1],
                                seed=SEED+1, lr=.00015, label='packet-anchor-recognition', dataset=dataset)
    torch.cuda.synchronize()
    trained = time.monotonic()
    model.eval().requires_grad_(False)
    folder = Path(rt['run_root']) / dataset
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, architecture=type(model).__name__,
                 parameters=sum(p.numel() for p in model.parameters()), code_commit=rt['code_commit'],
                 model_seed=SEED, steps=sum(STEPS), stage_steps=list(STEPS), fit_source_u=len(fit), batch=batch,
                 fit_raw_preserve=preserved, source_tx_reads=0, source_v_reads=0, target_reads=0,
                 recognizer_trained=False, preparation_seconds=prep-started, waveform_seconds=distilled-prep,
                 recognition_seconds=trained-distilled, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (folder / 'model.pt').open('xb') as stream:
        torch.save(dict(proof=proof, model=model.state_dict()), stream)
    joint.training.write_atomic(folder / 'fit.json', proof)

    packets = joint.source_io.packet_arrays(source, held, dataset)
    views = {'clean': joint.source_io.unit_iq(packets), **joint.projection.screening_views(packets, held, dataset, spawn)}
    observations = time.monotonic()
    results = screen(model, anchor, teacher, views, batch, dataset)
    evidence = dict(status='SOURCE_SCREENED', dataset=dataset, code_commit=rt['code_commit'], packets=len(held),
                    passes=stages.previous.passes(results), source_role='U_s', source_tx_reads=0, source_v_reads=0,
                    target_reads=0, simulation_seconds=observations-trained, scoring_seconds=time.monotonic()-observations,
                    views=results)
    joint.training.write_atomic(folder / 'screen.json', evidence)
    print('UNIFIED_PACKET_ANCHOR_SOURCE_SCREENED', dataset, evidence['passes'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        cmd = commands.add_parser(name)
        cmd.add_argument('runtime', type=Path)
        if name == 'worker':
            cmd.add_argument('dataset', choices=tuple(GPUS))
    pub = commands.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + name, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    dispatch = partial(joint.window_screen.dispatch, run=RUN, module=MODULE, gpus=GPUS)
    publish = partial(joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
