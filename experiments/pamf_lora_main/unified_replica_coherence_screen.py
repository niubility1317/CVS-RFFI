"""Fit receive-only repetition adjustments using the registered source pairs."""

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
from experiments.pamf_lora_main.unified_replica_coherence_model import ReplicaBasis, UnifiedReplicaCoherenceRestorer


MODULE = 'experiments.pamf_lora_main.unified_replica_coherence_screen'
RUN = '20261130-phase1-unified-replica-coherence-source-s2026113317-r01'
PARENT_COMMIT = '8a9e8de67acc7e350facb7d47f08f08f16d877c8'
SEED, STEPS = 2026113317, 480
BATCH, GPUS = joint.previous.BATCH, joint.GPUS
CANDIDATES = ('raw', 'parent', 'radial', 'coherent', 'learned')


def partition(ids):
    fit, used = joint.previous.fit_and_used(ids)
    _, continuous_panel = joint.previous.partition(ids)
    _, joint_panel = joint.partition(ids)
    unused = ids[~np.isin(ids, np.concatenate((used, continuous_panel, joint_panel)))]
    return fit, np.random.default_rng(SEED + 1).choice(unused, joint.projection.COUNT, replace=False)


def load_parent(model, runtime, dataset):
    folder = Path(runtime['project']) / 'runs' / joint.RUN / dataset
    proof = read(folder / 'fit.json')
    required = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=PARENT_COMMIT,
                    architecture='UnifiedJointClockRestorer', fit_source_u=fit_cache.FIT_COUNT, steps=joint.STEPS,
                    seed=joint.SEED, source_tx_reads=0, source_v_reads=0, target_reads=0, recognizer_trained=False)
    if any(proof.get(field) != value for field, value in required.items()):
        raise ValueError('Expected a legal frozen joint-clock parent')
    payload = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != proof:
        raise ValueError('Joint-clock checkpoint and frozen record disagree')
    model.parent.load_state_dict(payload['model'], strict=True)
    model.parent.eval().requires_grad_(False)


@torch.no_grad()
def cache_basis(model, packets, batch):
    values = [model.prepare(part) for part in packets.split(batch)]
    return ReplicaBasis(*(torch.cat(items) for items in zip(*values, strict=True)))


def margin(logits, reference):
    desired = logits.gather(1, reference[:, None]).squeeze(1)
    others = F.one_hot(reference, num_classes=logits.shape[1]).bool()
    return desired - logits.masked_fill(others, -torch.inf).amax(1)


def fit_objective(model, teacher, practical, clean, target, reference, minimum, keep):
    corrected, edit = model.blend(practical)
    logits = teacher(corrected)
    _, clean_edit = model.blend(clean)
    kl = F.kl_div(logits.log_softmax(1), target, reduction='none').sum(1)
    missed = (minimum - margin(logits, reference)).relu()
    change = edit.abs().square().mean(dim=1)
    return (((kl + .5 * missed) * (1 + .5 * keep)).mean()
            + .10 * (change * keep).mean() + .20 * clean_edit.abs().square().mean())


@torch.no_grad()
def readouts(model, teacher, views, batch):
    predictions, diagnostics = {}, {}
    for name, observations in views.items():
        batches, detected, edits = [], [], []
        for received in observations.split(batch):
            basis = model.prepare(received)
            learned, adjustment = model.blend(basis)
            radial = basis.anchor + basis.scale * basis.radial
            coherent = basis.anchor + basis.scale * basis.coherent
            logits = teacher(torch.cat((received, basis.anchor, radial, coherent, learned)))
            if not bool(logits.isfinite().all()):
                raise FloatingPointError('Nonfinite source classification')
            candidates = logits.argmax(1).unflatten(0, (len(CANDIDATES), len(received))).transpose(0, 1)
            batches.append(candidates)
            detected.append(basis.period)
            edits.append(torch.stack((basis.radial, basis.coherent, adjustment), dim=1).abs().square().mean(-1).sqrt())
        predictions[name] = torch.cat(batches)
        period = torch.cat(detected)
        count = period.bincount()
        common = int(count.argmax())
        medians = torch.cat(edits).median(dim=0).values.tolist()
        diagnostics[name] = dict(period=dict(most_frequent=common, packets=int(count[common]),
                                             median=float(period.float().median())),
                                 median_normalized_edit_rms=dict(zip(CANDIDATES[2:], medians, strict=True)))
    reference = predictions['clean'][:, 0]
    results = {}
    for name, pred in predictions.items():
        matches = pred == reference[:, None]
        raw = matches[:, 0]
        candidates = {key: joint.metrics.counts(raw, values)
                      for key, values in zip(CANDIDATES, matches.unbind(1), strict=True)}
        results[name] = dict(candidates=candidates, **diagnostics[name],
                             candidate_oracle=joint.metrics.counts(raw, matches.any(1)))
    return results


def passes(views):
    scores = {name: row['candidates']['learned']['recovered'] - row['candidates']['learned']['lost']
              for name, row in views.items()}
    return scores['practical_low_urban'] >= 6 and scores['practical_high'] >= 0 and scores['clean'] >= -2


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered replica-coherence worker')
    started = time.monotonic()
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, dataset)
    fit, screen = partition(np.asarray(ids))
    device = torch.device('cuda')
    torch.empty(1, device=device)
    torch.cuda.synchronize()
    begin_cache = time.monotonic()
    clean, practical, clean_logits, raw_logits = fit_cache.load_fit(rt, dataset, fit, device)
    torch.cuda.synchronize()
    cached = time.monotonic()
    torch.manual_seed(SEED)
    model = UnifiedReplicaCoherenceRestorer().to(device)
    load_parent(model, rt, dataset)
    teacher = joint.source_teacher(rt, dataset)
    reference = clean_logits.argmax(1)
    keep = reference == raw_logits.argmax(1)
    target = torch.where(keep[:, None], raw_logits, clean_logits).softmax(1)
    minimum = torch.where(keep, margin(raw_logits, reference).clamp(max=.5), .5)
    batch = BATCH[dataset]
    clean_basis, received_basis = (cache_basis(model, values, batch) for values in (clean, practical))
    torch.cuda.synchronize()
    train_start = time.monotonic()

    def loss(indices):
        training = ReplicaBasis(*(value[indices] for value in received_basis))
        retained = ReplicaBasis(*(value[indices] for value in clean_basis))
        return fit_objective(model, teacher, training, retained, target[indices], reference[indices],
                             minimum[indices], keep[indices])

    joint.optimizer.train_steps(model.gate, loss, device, size=len(fit), batch=batch,
                                steps=STEPS, seed=SEED, lr=.001, label='replica-coherence', dataset=dataset)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    root = Path(rt['run_root']) / dataset
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=rt['code_commit'], seed=SEED,
                 architecture=type(model).__name__, parameters=sum(p.numel() for p in model.parameters()),
                 trained_parameters=sum(p.numel() for p in model.gate.parameters()),
                 fit_source_u=len(fit), steps=STEPS, batch=batch, parent_run=joint.RUN, parent_commit=PARENT_COMMIT,
                 fit_cache=fit_cache.RUN, source_tx_reads=0, source_v_reads=0, target_reads=0, recognizer_trained=False,
                 cache_read_seconds=cached-begin_cache, total_preparation_seconds=train_start-started,
                 training_seconds=time.monotonic()-train_start, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root / 'model.pt').open('xb') as stream:
        torch.save(dict(proof=proof, model=model.state_dict()), stream)
    joint.training.write_atomic(root / 'fit.json', proof)

    start = time.monotonic()
    packets = joint.source_io.packet_arrays(source, screen, dataset)
    views = {'clean': joint.source_io.unit_iq(packets),
             **joint.projection.screening_views(packets, screen, dataset, spawn)}
    prepared = time.monotonic()
    scores = readouts(model, teacher, views, batch)
    result = dict(status='SOURCE_SCREENED', dataset=dataset, code_commit=rt['code_commit'], packets=len(screen),
                  source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, passes=passes(scores),
                  simulation_seconds=prepared-start, screening_seconds=time.monotonic()-prepared, views=scores)
    joint.training.write_atomic(root / 'screen.json', result)
    print('UNIFIED_REPLICA_COHERENCE_SOURCE_SCREENED', dataset, result['passes'], flush=True)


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
    dispatch = partial(joint.window_screen.dispatch, run=RUN, module=MODULE, gpus=GPUS)
    publish = partial(joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
