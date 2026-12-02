"""Separate trajectory evidence from edit direction, plus fit a protected positive gain."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.pamf_lora_main import unified_practical_trajectory_source as prior
from experiments.pamf_lora_main.unified_final_receiver_keep import PROTECTION_WEIGHT
from experiments.pamf_lora_main.unified_final_receiver_keep_source import receiver_ids
from experiments.pamf_lora_main.unified_practical_trajectory import NativeTrajectoryEvidenceGain, TrajectoryHead
from experiments.pamf_lora_main.unified_stage_precision_source import validate_cached
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261203-phase1-unified-practical-trajectory-factor-source-s2026123031-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_trajectory_factor_source'
STATUS = 'SOURCE_PRACTICAL_TRAJECTORY_FACTOR'
PREVIOUS_COMMIT = '5d91847a231aca80b71ad961a4c258499ae7c6d2'
GPUS = {'lora': 2, 'wisig': 7}
REUSED = (*prior.REUSED, *prior.ARMS)
FACTORS = ('factor_endpoints', 'factor_features', 'factor_directions', 'factor_full')
MASKS = ((False, False), (True, False), (False, True), (True, True))
LEARNED = ('guarded_gain_endpoints', 'guarded_gain_features')
READOUTS = (*FACTORS, *LEARNED)
MODES = (*REUSED, *READOUTS)
base, stage, lag, route, read, write = prior.base, prior.stage, prior.lag, prior.route, prior.read, prior.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the registered trajectory factorization run')
    return rt, project, root


def source_parent(project, side):
    root = project/'runs'/prior.RUN
    prior.parent.audit.terminal(root, prior.STATUS)
    folder = root/side
    record = read(folder/'fit.json')
    expected = prior.immutable_proof(side, PREVIOUS_COMMIT)
    if any(record.get(key) != value for key,value in expected.items()) or record['fit_packets'] != stage.cache.FIT_COUNT:
        raise ValueError('Expected the original source-only trajectory head')
    checkpoint = torch.load(folder/'head.pt', weights_only=True, map_location='cpu')
    if checkpoint['proof'] != record:
        raise ValueError('The original trajectory checkpoint and fit proof differ')
    head = TrajectoryHead()
    head.load_state_dict(checkpoint['weights'], strict=True)
    return head.cuda().eval().requires_grad_(False)


def controls(project, side):
    root = project/'runs'/prior.RUN
    ids, rx, days, predictions, waveform = prior.frozen(root, side, PREVIOUS_COMMIT)
    cols = [prior.MODES.index(name) for name in REUSED]
    return ids, rx, days, predictions[:,cols], waveform[:,cols]


def readouts(packed, model, frozen_head):
    received, strong, other = packed.unbind(0)
    ctx, valid = model.context(received, strong, other, model.trace(received))
    frozen = tuple(frozen_head.output(frozen_head.history_context(ctx, features=feat, directions=direct))
                   for feat,direct in MASKS)
    learned = model.head.readouts(ctx)
    waves = (*frozen, *learned)
    return (*waves, valid & torch.stack([wave.isfinite().all() for wave in waves]).all())


def proof_fields(side, code):
    return dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code,
        source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, native_smoke=True,
        steps=prior.STEPS, seed=prior.SEED, architecture='NativeTrajectoryEvidenceGain',
        direct_commit=prior.PARENT_COMMIT, factorial_checkpoint=PREVIOUS_COMMIT, radius=prior.RMS_LIMIT)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for the trajectory-factor fit')
    base.numerical_policy()
    torch.manual_seed(prior.SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    teacher = route.joint.source_teacher(rt, side)
    receivers = receiver_ids(project, side, ids)
    model = NativeTrajectoryEvidenceGain(prior.parent.make_model(project, side, fixed, anchor)).cuda()
    folder = root/side
    frames, guide, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    fit = prior.fit(rt, side, frames, guide, model, teacher, receivers=receivers, arms=LEARNED)
    frozen_head = source_parent(project, side)
    record = dict(proof_fields(side, rt['code_commit']), **fit, **timings,
                  parameters=sum(p.numel() for p in model.head.parameters()))
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=record, weights=model.head.state_dict()), stream)
    write(folder/'fit.json', record)
    print('PRACTICAL_TRAJECTORY_FACTOR_WEIGHTS_FROZEN', side, flush=True)
    graph = GraphCache(lambda x: readouts(x, model, frozen_head), validator=validate_cached)
    with torch.no_grad():
        sample = torch.stack(tuple(value[:stage.BATCH[side]] for value in frames[0]))
        eager, replay = readouts(sample, model, frozen_head), graph(sample)
        native = sample[0] if side == 'lora' else pair(sample[0])
        deployed = model(native)
        if not bool(eager[-1] & replay[-1]) or deployed.shape != native.shape or deployed.dtype != native.dtype:
            raise ValueError('Invalid native factor or phase-preserving output')
        for x,y in zip(eager[:-1],replay[:-1],strict=True):
            torch.testing.assert_close(x, y, rtol=1.e-5, atol=1.e-6)
        torch.testing.assert_close(deployed if side == 'lora' else complex_iq(deployed),
                                   eager[-2], rtol=1.e-5, atol=1.e-6)
    print('PRACTICAL_TRAJECTORY_FACTOR_NATIVE_REPLAY', side, 'PASS', flush=True)
    del frames, guide

    def predict(received, strong, other):
        *waves, valid = graph(torch.stack((received,strong,other)))
        if not bool(valid):
            raise FloatingPointError('Invalid native trajectory-factor prediction')
        return waves

    base.predict_cached(rt, project, folder, side, SimpleNamespace(readouts=predict), teacher,
                        controls(project, side), REUSED, READOUTS, reference_run=prior.RUN,
                        case_log='PRACTICAL_TRAJECTORY_FACTOR_CASE')


def frozen(root, side, code):
    proof = read(root/side/'fit.json')
    expected = proof_fields(side, code)
    if any(proof.get(k) != v for k,v in expected.items()) or proof['fit_packets'] != stage.cache.FIT_COUNT:
        raise ValueError('Expected the unchanged source-only phase-preserving fit')
    guard = proof['receiver_protection']
    if guard['weight'] != PROTECTION_WEIGHT or len(guard['pools']) != 5 or not proof['real_cache_replay']:
        raise ValueError('Incomplete five-receiver source fit')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=prior.STEPS, cases=stage.VIEWS, count=stage.COUNT)


def diagnose(_, ids, rx, predictions, truth):
    old_endpoint, old_full = (predictions[:,MODES.index(k)] for k in prior.ARMS)
    images = [predictions[:,MODES.index(k)] for k in FACTORS]
    hits = [value == truth for value in images]

    def paired(a,b,mask):
        x,y = hits[a][:,mask],hits[b][:,mask]
        repaired = (x & ~y).sum(-1)
        harmed = (~x & y).sum(-1)
        return dict(repaired=repaired.tolist(), harmed=harmed.tolist(), net=(repaired-harmed).tolist())

    def rows(mask):
        x0, x1, x2, x3 = (value[:,mask].sum(-1) for value in hits)
        return dict(packets=int(mask.sum()), features_at_endpoints=paired(1,0,mask), directions_without_features=paired(2,0,mask),
            features_with_directions=paired(3,2,mask), directions_with_features=paired(3,1,mask),
            interaction=(x3-x1-x2+x0).tolist())

    return dict(replayed_endpoints=np.count_nonzero(images[0] != old_endpoint,axis=1).tolist(),
                replayed_full=np.count_nonzero(images[-1] != old_full,axis=1).tolist(),
                overall=rows(np.ones(len(ids),dtype=bool)),by_receiver={str(v):rows(rx==v) for v in np.unique(rx)},
                by_transmitter={str(v):rows(truth==v) for v in np.unique(truth)})


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt, project, root, STATUS, frozen, MODES, READOUTS, REUSED, diagnostics=diagnose)


def dispatch(runtime):
    base.dispatch_run(runtime, spec, RUN, MODULE, STATUS, frozen, LEARNED, gpus=GPUS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action',required=True)
    for name in ('dispatch','worker','score'):
        command = actions.add_parser(name)
        command.add_argument('runtime',type=Path)
        if name == 'worker':
            command.add_argument('side',choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
