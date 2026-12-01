"""Learn a bounded native correction on the source-selected stronger branch."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from experiments.pamf_lora_main import unified_anchored_spectral_probe as prior
from experiments.pamf_lora_main import unified_complex_direction_screen as directions
from experiments.pamf_lora_main.data import VIEWS
from experiments.pamf_lora_main.unified_complex_direction_model import RMS_CAP, UnifiedComplexDirectionRestorer
from experiments.pamf_lora_main.unified_inherited_fusion import RAW_PRESERVATION_PROBABILITY, rms
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261201-phase1-unified-anchor-corrector-source-s2026120241-r01'
MODULE = 'experiments.pamf_lora_main.unified_anchor_corrector'
SEED, STEPS = 2026120241, 600
GPUS, BATCH, joint = prior.GPUS, prior.BATCH, prior.joint
read, write = prior.read, prior.write


def paired_context(anchor, other):
    a, b = anchor.abs(), other.abs()
    contrast = (b - a) / (a + b + 1.e-4)
    coherence = other * anchor.conj() / (a * b + .01)
    return torch.stack((contrast, coherence.real, coherence.imag), dim=1)


class UnifiedAnchorCorrector(nn.Module):
    def __init__(self, parent, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected the preselected source recovery branch')
        self.parent = parent
        self.anchor = anchor
        self.modifier = UnifiedComplexDirectionRestorer(conditioning_channels=3)

    def frozen_inputs(self, raw):
        parts = self.parent.branches(raw)
        protected = self.parent.gate(parts.features)[:, :1] >= RAW_PRESERVATION_PROBABILITY
        anchor = torch.where(protected, raw, parts[self.anchor])
        return anchor, parts[3-self.anchor], protected

    def edits(self, anchor, other):
        basis = self.modifier.analyse(anchor)
        additional = paired_context(basis.spectrum, self.modifier.analyse(other).spectrum)
        return self.modifier.edits_from_basis(basis, additional)

    def readouts(self, raw):
        anchor, other, protected = self.frozen_inputs(raw)
        scale, _, residual = self.edits(anchor, other)
        return anchor, torch.where(protected, anchor, anchor + scale * residual)

    def forward(self, received):
        if received.ndim == 3 and received.shape[1:] == (2, 256) and received.dtype == torch.float32 and len(received):
            return pair(self.readouts(complex_iq(received))[1])
        if received.ndim == 2 and received.shape[1] == 8192 and received.dtype == torch.complex64 and len(received):
            return self.readouts(received)[1]
        raise ValueError('Expected native complex64 LoRa I/Q or FP32 WiSig I then Q')


@torch.no_grad()
def training_pairs(model, teacher, observations, batch):
    anchor, other, logits, kept = [], [], [], []
    for waveforms in observations.split(batch):
        a, b, protected = model.frozen_inputs(waveforms)
        prediction = teacher(a)
        if not bool(prediction.isfinite().all()):
            raise FloatingPointError('Nonfinite source anchor prediction')
        anchor.append(a)
        other.append(b)
        logits.append(prediction)
        kept.append(protected.flatten())
    return tuple(torch.cat(item) for item in (anchor, other, logits, kept))


@torch.no_grad()
def screen(model, teacher, inputs, side):
    views = {}
    for scene in VIEWS:
        iq = inputs[scene]
        predictions, change = [], []
        for raw in iq.split(BATCH[side]):
            anchor, corrected = model.readouts(raw)
            waves = (anchor, corrected, raw) if scene == 'clean' else (anchor, corrected)
            predictions.append(prior.relative.predictions(teacher, *waves))
            change.append((rms(corrected - anchor) / rms(anchor)).flatten())
        decisions = torch.cat(predictions)
        enough = torch.cat(change)
        if scene == 'clean':
            label = decisions[:, 2]
        reference, corrected = (value == label for value in decisions[:, :2].unbind(1))
        repaired = int((corrected & ~reference).sum())
        harmed = int((reference & ~corrected).sum())
        views[scene] = dict(count=len(label), anchor=int(reference.sum()), corrected=int(corrected.sum()),
                            repaired=repaired, harmed=harmed, net=repaired-harmed,
                            median_relative_rms=float(enough.median()), maximum_relative_rms=float(enough.max()))
        print('UNIFIED_ANCHOR_CORRECTOR_VIEW', side, scene, len(label), repaired-harmed, flush=True)
    return views


def passes(views):
    net = {view: result['net'] for view, result in views.items()}
    return (net['clean'] >= 0 and net['practical_low_urban'] >= 0
            and min(net[view] for view in VIEWS[1:]) >= -2 and sum(net[view] for view in VIEWS[1:]) >= 2)


def worker(runtime, side):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered anchored correction worker')
    started = time.monotonic()
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, side)
    previous, parent, relative = prior.previous, prior.previous.parent, prior.relative
    exclusions = (parent.prior.SEED+1, parent.SEED+1, previous.SEED, previous.SEVEN_SEED,
                  relative.SEED+1, prior.SCREEN_SEED)
    fit, held = parent.prior.stages.previous.partition(np.asarray(ids), followup_seed=SEED+1, excluded_screens=exclusions)
    device, project = torch.device('cuda'), Path(rt['project'])
    clean, raw, clean_logits, raw_logits = parent.cache.load_fit(rt, side, fit, device)
    base = previous.load_model(project, side, device)
    teacher = joint.source_teacher(rt, side)
    torch.manual_seed(SEED)
    model = UnifiedAnchorCorrector(base, prior.load_anchor(project, side)).to(device)
    batch = BATCH[side]
    sample = raw[:batch]
    with torch.no_grad():
        native = pair(sample) if side == 'wisig' else sample
        anchor, corrected = model.readouts(sample)
        output = model(native)
        if output.shape != native.shape or output.dtype != native.dtype:
            raise ValueError('Correction differs from the original native I/Q interface')
        torch.testing.assert_close(corrected, anchor, atol=0, rtol=0)
        torch.testing.assert_close(complex_iq(output) if side == 'wisig' else output, anchor, atol=0, rtol=0)
        store = teacher(torch.cat((clean[:batch], sample)))
        torch.testing.assert_close(store, torch.cat((clean_logits[:batch], raw_logits[:batch])), rtol=1.e-5, atol=1.e-5)
    directions.direction_targets(model.modifier, teacher, anchor, clean_logits[:batch].argmax(1), exact_repairs_only=True)
    print('UNIFIED_ANCHOR_CORRECTOR_NATIVE_TEACHER_SMOKE', side, 'PASS', flush=True)
    del clean, raw_logits
    starting, secondary, logits, protected = training_pairs(model, teacher, raw, batch)
    del raw
    ready = time.monotonic()
    # The protected rows always return the original packet. Train the remaining rows in the same frame used at deployment.
    active = (~protected).nonzero().flatten()
    if len(active) < batch:
        raise ValueError('Expected a real batch of source observations requiring restoration')
    radial, full, weights, opportunity = directions.build_targets(
        model.modifier, teacher, starting[active], logits[active], clean_logits[active], batch, exact_repairs_only=True)
    starting, secondary = starting[active], secondary[active]
    del logits, clean_logits
    repair_indices = (weights > 1).nonzero().flatten()
    indices = torch.cat((torch.arange(len(radial), device=device), repair_indices))
    targets_ready = time.monotonic()
    print('UNIFIED_ANCHOR_CORRECTOR_TARGETS', side, opportunity, flush=True)

    def loss(draws):
        rows = indices[draws]
        _, predicted_radial, predicted = model.edits(starting[rows], secondary[rows])
        value = directions.waveform_loss(predicted, full[rows])
        return ((value + .35 * directions.waveform_loss(predicted_radial, radial[rows])) * weights[rows]).mean()

    joint.optimizer.train_steps(model.modifier, loss, device, size=len(indices), batch=batch, steps=STEPS, seed=SEED,
                                lr=.0008, label='anchor-local-correction', dataset=side)
    torch.cuda.synchronize()
    fitted = time.monotonic()
    model.eval().requires_grad_(False)
    folder = Path(rt['run_root']) / side
    proof = dict(status='SOURCE_FROZEN', dataset=side, code_commit=rt['code_commit'], parent=parent.RUN,
                 parent_code_commit=previous.PARENT_COMMIT, anchor=relative.BRANCHES[model.anchor], seed=SEED, steps=STEPS,
                 fit_packets=len(fit), active_packets=len(active), repeated_repairs=len(repair_indices), opportunity=opportunity,
                 rms_bound=RMS_CAP, modifier_parameters=sum(p.numel() for p in model.modifier.parameters()),
                 teacher_in_optimizer=False, source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                 frozen_preparation_seconds=ready-started, teacher_target_seconds=targets_ready-ready,
                 fit_seconds=fitted-targets_ready, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (folder / 'modifier.pt').open('xb') as stream:
        torch.save(dict(proof=proof, modifier=model.modifier.state_dict()), stream)
    write(folder / 'fit.json', proof)
    packets = joint.source_io.packet_arrays(source, held, side)
    views = {'clean': joint.source_io.unit_iq(packets), **previous.seven_views(packets, held, side, spawn)}
    observed = time.monotonic()
    evidence = screen(model, teacher, views, side)
    write(folder / 'screen.json', dict(status='SOURCE_SCREENED', dataset=side, code_commit=rt['code_commit'],
          source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, packets=len(held), screen_seed=SEED+1,
          views=evidence, passes=passes(evidence), simulation_seconds=observed-fitted, prediction_seconds=time.monotonic()-observed))


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    results = {side: read(root / side / 'screen.json') for side in GPUS}
    if any(row['status'] != 'SOURCE_SCREENED' or set(row['views']) != set(VIEWS) for row in results.values()):
        raise ValueError('Both seven-view source correction comparisons must be complete')
    decision = {side: row['passes'] for side, row in results.items()}
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', source_pass=all(decision.values()),
                                                         decisions=decision, target_reads=0))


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
