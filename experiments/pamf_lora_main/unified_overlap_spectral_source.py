"""Fit a common overlapping spectrum head and reuse verified source-V predictions."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_lag_filter_source as lag
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_lag_filter import LagResidualFusion
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_overlap_spectral import OverlapSpectralFusion
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq


RUN = '20261202-phase1-unified-practical-overlap-spectral-source-s2026122181-r01'
MODULE = 'experiments.pamf_lora_main.unified_overlap_spectral_source'
STATUS = 'SOURCE_PRACTICAL_OVERLAP_SPECTRAL'
LAG_COMMIT = 'e4fb710519084b664789a3e1ce917f2db55845a4'
GPUS = lag.GPUS
READOUTS = ('in_phase', 'overlap_complex')
MODES = (*lag.MODES, *READOUTS)
SEED = 2026122181
stage, route, read, write = lag.stage, lag.route, lag.read, lag.write
validation, provenance = stage.matched.validation, stage.matched.provenance


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable Practical overlapping spectrum run')
    return rt, project, root


def load_legacy(project, side):
    folder = project/'runs'/lag.RUN/side
    proof = read(folder/'fit.json')
    expected = dict(status=f'{lag.STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=LAG_COMMIT,
                    steps=lag.parent.STEPS, source_role='U_s', target_reads=0, source_v_reads=0, source_tx_reads=0)
    payload = torch.load(folder/'head.pt', weights_only=True, map_location='cpu')
    if any(proof.get(k) != value for k,value in expected.items()) or payload['proof'] != proof:
        raise ValueError('Archived lag replay requires the original same-contract frozen head')
    model = LagResidualFusion()
    model.load_state_dict(payload['weights'], strict=True)
    return model.cuda().eval().requires_grad_(False)


def v_contract(rt, side, ids):
    return dict(role='V_prediction_only', dataset=side, packet_ids=ids.tolist(),
                fixed_model=route.parent.RUN, model_commit=route.PARENT_COMMIT,
                strong=route.CONTROLS[side], frozen_sources=rt['frozen_sources'],
                observations_reference=lag.RUN, observations_commit=LAG_COMMIT, source_truth_reads=0, target_reads=0)


def save_scene(path, contract, scene, frame):
    payload = dict(contract=contract, scene=scene, waveforms=[x.detach().cpu().contiguous() for x in frame])
    with path.open('xb') as stream:
        torch.save(payload, stream)


def load_scene(path, contract, scene, device):
    payload = torch.load(str(path), weights_only=True, mmap=True, map_location='cpu')
    if payload['contract'] != contract or payload['scene'] != scene:
        raise ValueError('Prediction-only cache differs from the fixed source V panel')
    width = 8192 if contract['dataset'] == 'lora' else 256
    waveforms = payload['waveforms']
    if len(waveforms) != 3 or any(x.dtype != torch.complex64 or x.shape != (len(contract['packet_ids']), width)
                                  for x in waveforms):
        raise ValueError('Source-V branch cache changes packet count or native layout')
    return FusionInput(*(x.to(device) for x in waveforms))


@torch.no_grad()
def materialize(obs, side, scene, branch_graph):
    native = provenance.native_tensor(validation.load_array(obs, scene)).cuda()
    validate_native_iq(native)
    raw = native if native.ndim == 2 else complex_iq(native)
    reference, other = [], []
    for batch in native.split(stage.BATCH[side]):
        ref, alt, valid = branch_graph(batch)
        if not bool(valid & ref.isfinite().all() & alt.isfinite().all()):
            raise FloatingPointError('Invalid real source-V frozen branch cache')
        reference.append(ref.cpu())
        other.append(alt.cpu())
    return FusionInput(raw.cpu(), torch.cat(reference), torch.cat(other))


@torch.no_grad()
def decide(side, frame, model, teacher, clean):
    decisions, errors = [], []
    for start in range(0, len(frame.received), stage.BATCH[side]):
        stop = start + stage.BATCH[side]
        values = FusionInput(*(x[start:stop] for x in frame))
        waves = model.readouts(*values)
        readout_count = len(waves)
        if start == 0:
            logits = teacher(torch.cat((values.reference, *waves)))
            guide, logits = logits[:len(values.received)], logits[len(values.received):]
            control = np.asarray(guide.argmax(1).cpu().tolist(), dtype=np.int16)
        else:
            logits = teacher(torch.cat(waves))
        if (logits.shape != (readout_count*len(values.received), validation.CLASSES_PER_SIDE[side])
                or not bool(logits.isfinite().all()) or not all(bool(x.isfinite().all()) for x in waves)):
            raise FloatingPointError('Invalid source-V cached recognition')
        decisions.append(np.asarray(logits.argmax(1).reshape(readout_count,-1).cpu().tolist(), dtype=np.int16))
        values = [stage.matched.waveform_error(x, clean[start:stop]) for x in waves]
        errors.append(np.asarray(torch.stack(values).cpu().tolist(), dtype=np.float32))
    return np.concatenate(decisions, axis=1), np.concatenate(errors, axis=1), control


def fit_frozen(folder, code, side):
    fit = read(folder/'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code,
                    source_role='U_s', steps=lag.parent.STEPS, fit_packets=stage.cache.FIT_COUNT,
                    target_reads=0, source_v_reads=0, source_tx_reads=0, inputs_reloaded_from_cache=True)
    if any(fit.get(k) != v for k,v in expected.items()):
        raise ValueError('Source V cache and prediction require a fully frozen native head')


@torch.no_grad()
def predict(rt, project, root, side, model, teacher):
    folder = root/side
    fit_frozen(folder, rt['code_commit'], side)
    earlier = lag.frozen(project/'runs'/lag.RUN, side, LAG_COMMIT)
    ids, rx, days, original, original_errors = earlier
    obs = provenance.source_observations(project, side, earlier)
    root_cache = folder/'source-v-branches'
    root_cache.mkdir()
    contract = v_contract(rt, side, ids)
    legacy = load_legacy(project, side)
    graph = GraphCache(model.native_references, validator=validate_native_iq)
    timings = dict(materialization_seconds=0., load_seconds=0., archived_head_seconds=0., candidate_seconds=0.)
    decisions, errors = [], []
    clean = None
    for i, scene in enumerate(stage.VIEWS):
        path = root_cache/f'{scene}.pt'
        start = time.monotonic()
        snapshot = materialize(obs, side, scene, graph)
        save_scene(path, contract, scene, snapshot)
        timings['materialization_seconds'] += time.monotonic() - start
        start = time.monotonic()
        frame = load_scene(path, contract, scene, 'cuda')
        torch.cuda.synchronize()
        timings['load_seconds'] += time.monotonic() - start
        for a,b in zip(snapshot,frame,strict=True):
            torch.testing.assert_close(a[:1],b[:1].cpu(),rtol=0,atol=0)
        del snapshot
        if scene == 'clean':
            clean = frame.received
        start = time.monotonic()
        replay, _, ref = decide(side, frame, legacy, teacher, clean)
        timings['archived_head_seconds'] += time.monotonic() - start
        archived = original[i,-len(lag.READOUTS):]
        if not np.array_equal(replay, archived) or not np.array_equal(ref, original[i,1,:len(ref)]):
            raise ValueError('Cached decisions differ from the original exact same-packet frozen controls')
        start = time.monotonic()
        candidate, distortion, _ = decide(side, frame, model.fusion, teacher, clean)
        timings['candidate_seconds'] += time.monotonic() - start
        decisions.append(candidate)
        errors.append(distortion)
        print('OVERLAP_SPECTRAL_SOURCE_CASE', side, scene, len(ids), 'REPLAY_EXACT', flush=True)
    write(root_cache/'index.json', dict(status='V_BRANCHES_FROZEN', contract=contract, cases=list(stage.VIEWS),
                                        replayed_columns=list(lag.READOUTS), replayed_decisions=2*len(ids)*len(stage.VIEWS),
                                        **timings))
    with (folder/'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids, rx=rx, days=days, predictions=np.concatenate((original,np.stack(decisions)),1),
                 waveform=np.concatenate((original_errors,np.stack(errors)),1))
    write(folder/'predictions-frozen.json', dict(status='SOURCE_CHANNEL_STRUCTURE_PREDICTIONS_FROZEN',
          dataset=side,count=len(ids),source_role='V',cases=list(stage.VIEWS),modes=list(MODES),
          code_commit=rt['code_commit'],source_truth_reads=0,target_reads=0,reused=list(lag.MODES),
          reference_run=lag.RUN,source_prediction_seconds=timings['load_seconds']+timings['candidate_seconds'],
          exact_archived_decisions=2*len(ids)*len(stage.VIEWS), **timings))


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected registered overlap-spectrum GPU')
    numerical_policy()
    torch.manual_seed(lag.parent.SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    model = lag.fit(rt, side, source, ids, spawn, fixed, anchor, teacher, make_head=OverlapSpectralFusion,
                    fit_status=STATUS, label='overlap-spectral')
    predict(rt, project, root, side, model, teacher)


def frozen(root, side, code):
    fit_frozen(root/side, code, side)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=lag.parent.STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Both source panels must freeze before independent CPU truth')
    complete = {side:frozen(root,side,rt['code_commit']) for side in GPUS}
    for side,(ids,rx,days,predictions,waves) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        base = ('full','half_strength_merge','lag_off','lag_filter')
        comparisons, coverage = {}, {}
        hits = predictions == truth
        ref, other = (hits[:,MODES.index(name)] for name in ('full','other'))
        for candidate in READOUTS:
            names = (*base,'in_phase',candidate) if candidate == 'overlap_complex' else (*base,candidate)
            cols = [MODES.index(name) for name in names]
            result = summarize(predictions[:,cols], truth, rx, days, names, draws=2000, seed=SEED)
            comparisons[candidate] = dict(scores=result, passes=lag.parent.gain.replication.panel.parent.stage.qualifies(result))
            coverage[candidate] = lag.parent.gain.counts(ref,other,hits[:,MODES.index(candidate)][:,None])
        write(root/side/'source-scores.json', dict(status=f'{STATUS}_SCORED',dataset=side,truth_last=True,
            target_reads=0,comparisons=comparisons,coverage=coverage,
            cases=stage.matched.report_cases(predictions,truth,waves,modes=MODES,cases=stage.VIEWS)))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime,run=RUN,module=MODULE,gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root,side,rt['code_commit'])
        atomic(root/'state.json',dict(status=f'{STATUS}_FROZEN',target_reads=0))
        with (root/'score.log').open('x',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'score',str(runtime)],check=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        scores = {side:read(root/side/'source-scores.json') for side in GPUS}
        if any(x['status'] != f'{STATUS}_SCORED' or not x['truth_last'] for x in scores.values()):
            raise ValueError('Missing verified independent overlap-spectrum source scores')
    except (OSError,ValueError,subprocess.SubprocessError):
        atomic(root/'state.json',dict(status=f'{STATUS}_SCORING_FAILED',target_reads=0))
        raise
    passes = {name:{side:x['comparisons'][name]['passes'] for side,x in scores.items()} for name in READOUTS}
    atomic(root/'state.json',dict(status=f'{STATUS}_SCORED',truth_last=True,target_reads=0,passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation',required=True)
    for name in ('dispatch','worker','score'):
        command = commands.add_parser(name)
        command.add_argument('runtime',type=Path)
        if name == 'worker':
            command.add_argument('side',choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('operation')](**args)
