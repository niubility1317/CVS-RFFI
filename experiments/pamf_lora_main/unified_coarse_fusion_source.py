"""Fit the common early correction on legal U and score on the matched source V."""

import argparse
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_hard_pair_curriculum as curriculum
from experiments.pamf_lora_main import unified_native_deep_adaptation as pre
from experiments.pamf_lora_main import unified_source_fit_cache as cache
from experiments.pamf_lora_main import unified_stage_refinement_source as stage
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_coarse_fusion import UnifiedCoarseFusion
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


MODULE = 'experiments.pamf_lora_main.unified_coarse_fusion_source'
RUN = '20261201-phase1-unified-coarse-fusion-source-s2026120311-r01'
HARD_RUN = '20261201-phase1-unified-hardpair-fusion-source-s2026120321-r01'
SEED, STEPS = 2026120311, 480
HARD_SEED = 2026120321
COARSE_COMMIT = 'a3c7d8d0362e0770fc73f6c23c3a9509e3c42567'
STAGE_COMMIT = '0c977dee949bef143dab067c7d518a20efb02828'
GPUS, BATCH, COUNT, VIEWS = stage.GPUS, stage.BATCH, stage.COUNT, stage.VIEWS
read, write = pre.read, pre.write


def runtime_spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    run = rt['run_id']
    if run not in (RUN, HARD_RUN) or root != project / 'runs' / run:
        raise ValueError('Expected the immutable coarse-fusion source run')
    return rt, project, root


@torch.no_grad()
def smoke(model, teacher, side, first, clean, clean_logits, received_logits):
    raw = first[:BATCH[side]]
    native = pair(raw) if side == 'wisig' else raw
    actual = model(native)
    truth_blind_reference = pre.branch_waveform(model.model, raw, model.anchor)
    expected = pair(truth_blind_reference) if side == 'wisig' else truth_blind_reference
    torch.testing.assert_close(actual, expected, rtol=2.e-5, atol=2.e-6)
    if actual.shape != native.shape or actual.dtype != native.dtype:
        raise ValueError('Coarse fusion changed the native packet layout')
    sample_logits = teacher(torch.cat((clean[:len(raw)], raw)))
    torch.testing.assert_close(sample_logits, torch.cat((clean_logits[:len(raw)], received_logits[:len(raw)])),
                               rtol=1.e-5, atol=1.e-5)
    print('SOURCE_COARSE_REAL_CHECKPOINT_SMOKE', side, 'PASS', flush=True)


def fit(rt, side, source, source_ids, spawn, model, teacher):
    started = time.monotonic()
    device = next(model.parameters()).device
    ids, _ = cache.previous.fit_and_used(np.asarray(source_ids))
    clean, first, clean_logits, received_logits = cache.load_fit(rt, side, ids, device)
    smoke(model, teacher, side, first, clean, clean_logits, received_logits)
    after_cache = time.monotonic()
    packets = pre.joint.source_io.packet_arrays(source, ids, side)
    hard = rt['run_id'] == HARD_RUN
    partner = curriculum.PARTNER if hard else pre.PRACTICAL_PARTNER
    second = pre.partner_observations(packets, ids, side, spawn, practical_partner=partner)
    generated = time.monotonic()
    fixed, anchor, batch = model.model, model.anchor, BATCH[side]
    waveforms, fixed_logits = pre.reference_views(fixed, teacher, first, second, anchor, batch)
    clean_labels = clean_logits.argmax(1)
    clean_panel = clean[::5].contiguous()
    with torch.no_grad():
        fixed_clean = torch.cat([pre.branch_waveform(fixed, raw, anchor) for raw in clean_panel.split(batch)])
    sampler, emphasis = None, {}
    if hard:
        low = curriculum.low_urban_mask(len(ids), device)
        failed = fixed_logits.argmax(-1) != clean_labels[None]
        hard_rows = np.asarray(failed.any(0).cpu().tolist(), dtype=bool)
        sampler = curriculum.failure_sampler(hard_rows)
        confidence = clean_logits.softmax(1).amax(1)
        emphasis = dict(hard_packets=int(hard_rows.sum()), failed_packet_views=int(failed.sum()),
                        failed_low_urban=int((failed & low).sum()), low_urban_views=int(low.sum()))
        print('SOURCE_HARD_PAIR_POOL', side, emphasis, flush=True)
    ready = time.monotonic()

    def loss(indices):
        panel = indices % len(clean_panel)
        inputs = torch.cat((first[indices], second[indices], clean_panel[panel]))
        output, _, valid = model.restore(inputs)
        if not bool(valid):
            raise FloatingPointError('Nonfinite coarse fusion in source training')
        a, b, protected = output.chunk(3)
        scores = teacher(torch.cat((a, b))).unflatten(0, (2, len(indices)))
        if hard:
            recognition = curriculum.recognition_loss(
                scores, fixed_logits[:, indices], clean_labels[indices], confidence[indices], low[:, indices])
            stability = pre.drift(torch.stack((a, b)), waveforms[:, indices]).mean() / (.075 ** 2)
            preservation = pre.drift(protected, fixed_clean[panel]).mean() / (.05 ** 2)
            return recognition + .10 * stability + .50 * preservation
        return pre.fit_objective(scores, fixed_logits[:, indices], clean_labels[indices], torch.stack((a, b)),
                                 waveforms[:, indices], protected, fixed_clean[panel])

    seed = HARD_SEED if hard else SEED
    pre.joint.optimizer.train_steps(model.correction, loss, device, size=len(ids), batch=batch,
                                    steps=STEPS, seed=seed, lr=.0003, label='native-coarse-correction', dataset=side,
                                    sample_indices=sampler)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    folder = Path(rt['run_root']) / side
    proof = dict(status='SOURCE_COARSE_FROZEN', dataset=side, code_commit=rt['code_commit'],
                 parent=stage.validation.route.parent.RUN, parent_code_commit=stage.validation.route.PARENT_COMMIT,
                 source_fit_cache=cache.RUN, anchor=model.anchor, fit_packets=len(ids), steps=STEPS, seed=seed,
                 source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, reader_updated=False,
                 parameters=sum(p.numel() for p in model.correction.parameters()),
                 cache_and_smoke_seconds=after_cache-started, partner_seconds=generated-after_cache,
                 reference_seconds=ready-generated, training_seconds=time.monotonic()-ready,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated(), **emphasis)
    with (folder / 'correction.pt').open('xb') as stream:
        torch.save(dict(proof=proof, correction=model.correction.state_dict()), stream)
    write(folder / 'fit.json', proof)


def previous_validation(project, side):
    root = project / 'runs' / stage.RUN
    state = read(root / 'state.json')
    if state['status'] != 'SOURCE_STAGE_SCORED' or not state['truth_last'] or state['target_reads'] != 0:
        raise ValueError('Expected the registered frozen source V prediction matrix')
    ids, rx, days, decisions = stage.frozen_prediction(root, side, STAGE_COMMIT)
    return ids, rx, days, decisions[:, stage.READOUTS.index('full')]


@torch.no_grad()
def predict(model, teacher, values, graph, side, reference):
    result = []
    for start in range(0, len(values), BATCH[side]):
        raw = stage.validation.as_complex(values[start:start+BATCH[side]])
        native = pair(raw) if side == 'wisig' else raw
        output, valid = graph(native)
        if not bool(valid) or output.shape != native.shape or output.dtype != native.dtype:
            raise ValueError('Invalid native coarse-fusion output')
        if start == 0:
            fixed = pre.branch_waveform(model.model, raw, model.anchor)
            fixed_labels = np.asarray(teacher(fixed).argmax(1).cpu().tolist(), dtype=np.int16)
            if not np.array_equal(fixed_labels, reference[:len(raw)]):
                raise ValueError('Source observation does not match the frozen same-packet control')
        logits = teacher(complex_iq(output) if side == 'wisig' else output)
        if logits.shape != (len(raw), stage.validation.CLASSES_PER_SIDE[side]) or not bool(logits.isfinite().all()):
            raise ValueError('Invalid frozen-reader output for coarse fusion')
        result.append(np.asarray(logits.argmax(1).cpu().tolist(), dtype=np.int16))
    return np.concatenate(result)


def predict_v(rt, project, side, model, teacher, spawn):
    folder = Path(rt['run_root']) / side
    previous_ids, previous_rx, previous_days, controls = previous_validation(project, side)
    reuse = side == 'lora' and rt['run_id'] == HARD_RUN
    save = side == 'lora' and not reuse
    if reuse:
        previous = project / 'runs' / RUN
        if not read(previous / side / 'predictions-frozen.json')['cached_native_observations']:
            raise ValueError('Expected the frozen LoRa source IQ cache')
        ids, rx, days, _ = frozen(previous, side, COARSE_COMMIT)
        observations = previous / side / 'source-observations'
        views = ((view, stage.validation.load_array(observations, view)) for view in VIEWS)
    elif save:
        ids, rx, days, views = stage.lora_observations(project, spawn, lambda values: values)
        observations = folder / 'source-observations'
        observations.mkdir()
    else:
        _, source = stage.validation.wisig_config(project)
        ids, rx, days = (stage.validation.load_array(source, k) for k in ('physical_ids','rx','day'))
        if not np.all(stage.validation.load_array(source, 'roles') == 'V'):
            raise ValueError('Unexpected role in the WiSig validation set')
        views = ((view, stage.validation.load_array(source, view)) for view in VIEWS)
    if not all(np.array_equal(a,b) for a,b in zip((ids,rx,days),(previous_ids,previous_rx,previous_days),strict=True)):
        raise ValueError('Source V differs from the previous frozen same-packet control')
    graph = GraphCache(model.run_native, validator=validate_native_iq)
    started = time.monotonic()
    rows, seconds = [], {}
    for i, (view, values) in enumerate(views):
        shape, dtype = ((len(ids), 8192), np.complex64) if side == 'lora' else ((len(ids), 2, 256), np.float32)
        if view != VIEWS[i] or values.shape != shape or values.dtype != dtype:
            raise ValueError('Incomplete or non-native source V observations')
        if save:
            with (observations/f'{view}.npy').open('xb') as stream:
                np.save(stream, values, allow_pickle=False)
        candidate = predict(model, teacher, values, graph, side, controls[i])
        rows.append(np.stack((controls[i], candidate)))
        seconds[view] = time.monotonic()-started
        print('SOURCE_COARSE_PREDICTED', side, view, len(ids), flush=True)
    with (folder / 'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids, rx=rx, days=days, decisions=np.stack(rows))
    write(folder / 'predictions-frozen.json', dict(status='SOURCE_COARSE_PREDICTIONS_FROZEN',
          dataset=side, source_role='V', code_commit=rt['code_commit'], base_predictions=stage.RUN,
          count=len(ids), views=list(VIEWS), source_truth_reads=0, target_reads=0,
          elapsed_seconds=time.monotonic()-started, cumulative_view_seconds=seconds,
          cached_native_observations=save, reused_lora_observations=RUN if reuse else None))


def worker(runtime, side):
    rt, project, root = runtime_spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered coarse-fusion GPU')
    numerical_policy()
    torch.manual_seed(SEED)
    route = stage.validation.route
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, torch.device('cuda'))
    model = UnifiedCoarseFusion(fixed, stage.load_anchor(project, side)).cuda().eval()
    fit(rt, side, source, ids, spawn, model, teacher)
    predict_v(rt, project, side, model, teacher, spawn)


def frozen(root, side, commit):
    folder = root / side
    proof = read(folder / 'predictions-frozen.json')
    expected = dict(status='SOURCE_COARSE_PREDICTIONS_FROZEN', dataset=side, source_role='V',
                    code_commit=commit, base_predictions=stage.RUN, count=COUNT[side],
                    views=list(VIEWS), source_truth_reads=0, target_reads=0)
    fit_proof = read(folder / 'fit.json')
    if (any(proof.get(k)!=v for k,v in expected.items()) or fit_proof['status']!='SOURCE_COARSE_FROZEN'
            or fit_proof['code_commit']!=commit or fit_proof['steps']!=STEPS
            or any(fit_proof[k] for k in ('source_tx_reads','source_v_reads','target_reads','reader_updated'))):
        raise ValueError('Expected both independently frozen source experiments')
    with np.load(folder / 'source-predictions.npz', allow_pickle=False) as data:
        ids, rx, days, labels = (data[key] for key in ('ids','rx','days','decisions'))
    if (not stage.validation.valid_ids(ids, COUNT[side]) or rx.shape!=ids.shape or days.shape!=ids.shape
            or labels.shape!=(len(VIEWS),2,len(ids)) or labels.dtype.kind!='i'
            or labels.min()<0 or labels.max()>=stage.validation.CLASSES_PER_SIDE[side]):
        raise ValueError('Illegal or incomplete source predictions')
    return ids, rx, days, labels


def score(runtime, side):
    rt, project, root = runtime_spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Source truth is only for the independent CPU scorer')
    predictions = {name: frozen(root, name, rt['code_commit']) for name in GPUS}
    ids, rx, days, matrix = predictions[side]
    truth = stage.validation.source_truth(project, side, ids, rx)
    summary = summarize(matrix, truth, rx, days, ('full', 'coarse_fusion'), draws=2000, seed=SEED)
    write(root/side/'source-scores.json', dict(status='SOURCE_COARSE_SCORED', dataset=side, truth_last=True,
          target_reads=0, passes=stage.qualifies(summary), scores=summary))


def dispatch(runtime):
    rt, _, root = runtime_spec(runtime)
    route = stage.validation.route
    route.joint.window_screen.run_workers(runtime, run=rt['run_id'], module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root/'state.json', dict(status='SOURCE_COARSE_PREDICTIONS_FROZEN', target_reads=0))
        for side in GPUS:
            with (root/side/'score.log').open('x', encoding='utf-8') as log:
                subprocess.run([sys.executable,'-u','-m',MODULE,'score',str(runtime),side], check=True,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT)
        scores = {side: read(root/side/'source-scores.json') for side in GPUS}
        if any(row['status']!='SOURCE_COARSE_SCORED' or not row['truth_last'] for row in scores.values()):
            raise ValueError('Incomplete independent source assessment')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status='SOURCE_COARSE_SCORING_FAILED', target_reads=0))
        raise
    atomic(root/'state.json', dict(status='SOURCE_COARSE_SCORED', truth_last=True, target_reads=0,
                                 qualifying={side:row['passes'] for side,row in scores.items()},
                                 common_candidate=all(row['passes'] for row in scores.values())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch','worker','score'):
        command = sub.add_parser(action)
        command.add_argument('runtime', type=Path)
        if action != 'dispatch':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
