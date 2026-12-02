"""Freeze and compare independent changes to the native final prior context and CG initial iterate."""

import argparse
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments.pamf_lora_main import unified_practical_final_prior_source as previous
from experiments.pamf_lora_main.unified_final_receiver_keep import PROTECTION_WEIGHT, ReceiverLowUrbanKeep
from experiments.pamf_lora_main.unified_final_receiver_keep_source import receiver_ids
from experiments.pamf_lora_main.unified_hard_pair_curriculum import failure_sampler
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_practical_last_stage_start import (
    ARMS, DIAGNOSTICS, EDIT_LIMIT, READOUTS, LastStageContext, NativeLastStageStart,
)
from experiments.pamf_lora_main.unified_practical_stage_tuning import repair_and_group_keep
from experiments.pamf_lora_main.unified_stage_precision_source import validate_cached
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261203-phase1-unified-practical-last-stage-start-source-s2026123073-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_last_stage_start_source'
STATUS = 'SOURCE_PRACTICAL_LAST_STAGE_START'
GPUS = {'lora': 3, 'wisig': 7}
SEED, STEPS, LR = 2026123073, 480, .0015
REUSED = previous.REUSED
MODES = (*REUSED, *READOUTS)
base, stage, lag, route, read, write = previous.base, previous.stage, previous.lag, previous.route, previous.read, previous.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the registered final-stage startup experiment')
    return rt, project, root


@torch.no_grad()
def source_smoke(side, model, frame, teacher, original):
    batch = stage.BATCH[side]
    received, strong, other = (value[:batch] for value in frame)
    cached, ok = model.prepare_cached(received, strong, other)
    native = received if side == 'lora' else pair(received)
    deployed, deployed_ok = model.prepare(received)
    if not bool(ok & deployed_ok):
        raise FloatingPointError('Invalid native source start')
    torch.testing.assert_close(deployed.strong, strong, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(deployed.features, cached.features, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(teacher(strong), original[:batch], rtol=1.e-5, atol=1.e-5)
    from_original = model.prior_at(cached, cached.original_start, cached.original_adjoint)
    torch.testing.assert_close(from_original, cached.original_prior, rtol=1.e-5, atol=1.e-6)
    zero_shares = torch.zeros_like(model.shares(cached))
    reset = model.learned_final(cached, zero_shares, cached.action())
    torch.testing.assert_close(reset, cached.original_end, rtol=1.e-5, atol=1.e-6)
    y = model(native)
    if y.shape != native.shape or y.dtype != native.dtype:
        raise ValueError('The restored IQ does not match the native input')
    torch.testing.assert_close(y if side == 'lora' else complex_iq(y), model.learned(cached), rtol=1.e-5, atol=1.e-6)
    print('LAST_STAGE_START_SOURCE_SMOKE', side, 'PASS', flush=True)


def packed_context(model, packed):
    context, valid = model.prepare_cached(*packed.unbind(0))
    return (*context, valid)


@torch.no_grad()
def prepare_contexts(model, frames, batch):
    graph = GraphCache(lambda packed: packed_context(model, packed), validator=validate_cached)
    contexts = []
    for frame in frames:
        parts = []
        for chunk in zip(*(value.split(batch) for value in frame), strict=True):
            *fields, valid = graph(torch.stack(chunk))
            if not bool(valid):
                raise FloatingPointError('Invalid last-stage fit context')
            parts.append(fields)
        contexts.append(LastStageContext(*(torch.cat(values) for values in zip(*parts, strict=True))))
    return tuple(contexts)


def select_context(contexts, indices):
    return LastStageContext(*(torch.cat([value[rows] for value, rows in zip(tensors, indices, strict=True)])
                              for tensors in zip(*contexts, strict=True)))


@torch.no_grad()
def heldout(model, cache, held, guide, teacher, batch):
    old, labels, confidence, _, low = guide
    counts = dict(repaired=0, harmed=0, low_repaired=0, low_harmed=0)
    for rows in held.split(batch):
        context = select_context(cache[:2], (rows, rows))
        truth = labels[rows].repeat(2)
        trusted = confidence[rows].repeat(2) >= base.TRUST
        severe = low[:, rows].flatten()
        original = old[:, rows].argmax(-1).flatten() == truth
        restored = teacher(model.learned(context)).argmax(-1) == truth
        repair = restored & ~original & trusted
        harm = ~restored & original & trusted
        for key, value in (('repaired', repair), ('harmed', harm),
                           ('low_repaired', repair & severe), ('low_harmed', harm & severe)):
            counts[key] += int(value.sum())
    return counts


def fit(side, model, frames, guide, teacher, receivers):
    old, labels, confidence, _, low = guide
    source_smoke(side, model, frames[0], teacher, old[0])
    perm = route.joint.optimizer.tensor(np.random.default_rng(SEED).permutation(len(labels)), labels.device)
    held, train = perm.split((len(perm)//5, len(perm)-len(perm)//5))
    clean_positions = torch.arange(0, len(labels), 5, device=labels.device)
    if len(clean_positions) != len(frames[-1].received):
        raise ValueError('The Clean subset must follow the registered source U order')
    quiet = (~torch.isin(clean_positions, held)).nonzero().flatten()
    failed = ((old[:, train].argmax(-1) != labels[train]) & (confidence[None, train] >= base.TRUST)).any(0)
    sampler = failure_sampler(np.asarray(failed.cpu().tolist(), dtype=np.bool_))
    guard = ReceiverLowUrbanKeep(receivers, train, labels, confidence, low, old, old,
                                 seed=SEED+2, trust=base.TRUST)
    start = time.monotonic()
    cache = prepare_contexts(model, frames, stage.BATCH[side])
    torch.cuda.synchronize()
    context_seconds = time.monotonic() - start

    def objective(rows):
        n = len(rows)
        source = train[rows]
        clean = quiet[rows % len(quiet)]
        mixed = select_context(cache, (source, source, clean))
        guard_rows = guard.draw()
        fragile = [torch.where(guard.view[guard_rows].bool().reshape(-1, *([1]*(a.ndim-1))),
                               b[guard_rows], a[guard_rows]) for a, b in zip(*cache[:2], strict=True)]
        joint = LastStageContext(*(torch.cat((a, b)) for a, b in zip(mixed, fragile, strict=True)))
        noisy, clean_wave, protected = model.learned(joint).split((2*n, n, len(guard_rows)))
        scores, keep_scores = teacher(torch.cat((noisy, protected))).split((2*n, len(guard_rows)))
        repair, keep = repair_and_group_keep(scores.unflatten(0, (2, n)), old[:, source], labels[source],
            confidence[source], low[:, source], noisy.unflatten(0, (2, n)),
            mixed.strong[:2*n].unflatten(0, (2, n)), clean_wave, mixed.strong[-n:])
        return repair + .85 * keep + PROTECTION_WEIGHT * guard.loss(keep_scores, guard_rows)

    start = time.monotonic()
    route.joint.optimizer.train_steps(model.head, objective, labels.device, size=len(train), batch=base.FIT_BATCH[side],
        steps=STEPS, seed=SEED, lr=LR, label='last_stage_shares', dataset=side, sample_indices=sampler)
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    model.eval().requires_grad_(False)
    audit = heldout(model, cache, held, guide, teacher, stage.BATCH[side])
    return dict(fit_packets=len(perm), train_packets=len(train), held_packets=len(held), holdout=audit,
                fit_context_seconds=context_seconds, optimization_seconds=seconds,
                receiver_protection=dict(weight=PROTECTION_WEIGHT, pools=guard.counts))


def case(model, packed):
    context, valid = model.prepare_cached(*packed.unbind(0))
    waves, shares = model.readouts(context)
    delta = (context.coarse_start-context.original_start).abs().square().mean(-1, keepdim=True).sqrt()
    relative_start = delta / rms(context.original_start)
    edits = [(y-context.strong).abs().square().mean(-1, keepdim=True).sqrt() / rms(context.strong)
             for y in waves[len(DIAGNOSTICS):]]
    geometry = torch.cat((relative_start, shares, *edits), dim=1)
    valid = torch.stack((valid, geometry.isfinite().all(), *(wave.isfinite().all() for wave in waves))).all()
    return (*waves, geometry, valid)


def proof(side, code):
    return dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, seed=SEED, steps=STEPS,
                source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, native_smoke=True,
                original_last_prior_frozen=True, reference_start='coarse_map', edit_limit=EDIT_LIMIT,
                readouts=list(READOUTS))


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for the native start experiment')
    base.numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    receivers = receiver_ids(project, side, ids)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    teacher = route.joint.source_teacher(rt, side)
    model = NativeLastStageStart(fixed, anchor).cuda()
    folder = root/side
    frames, guide, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    trained = fit(side, model, frames, guide, teacher, receivers)
    info = dict(proof(side, rt['code_commit']), **trained, **timings,
                trainable_parameters=sum(p.numel() for p in model.head.parameters()))
    with (folder/'shares.pt').open('xb') as stream:
        torch.save(dict(proof=info, state_dict=model.head.state_dict()), stream)
    write(folder/'fit.json', info)
    print('LAST_STAGE_START_WEIGHTS_FROZEN', side, flush=True)
    graph = GraphCache(lambda packed: case(model, packed), validator=validate_cached)
    with torch.no_grad():
        packet = torch.stack(tuple(x[:stage.BATCH[side]] for x in frames[0]))
        eager, replay = case(model, packet), graph(packet)
        native = packet[0] if side=='lora' else pair(packet[0])
        deployed = model(native)
        if not bool(eager[-1] & replay[-1]):
            raise FloatingPointError('Invalid fitted original-branch replay')
        torch.testing.assert_close(deployed if side=='lora' else complex_iq(deployed), eager[READOUTS.index('learned_shares')],
                                   rtol=1.e-5, atol=1.e-6)
        for x, y in zip(eager[:-1], replay[:-1], strict=True):
            torch.testing.assert_close(x, y, rtol=1.e-5, atol=1.e-6)
    print('LAST_STAGE_START_NATIVE_REPLAY', side, 'PASS', flush=True)
    del frames, guide
    controls = previous.combined_controls(project, side)
    telemetry = []

    def readouts(received, strong, other):
        *waves, data, ok = graph(torch.stack((received, strong, other)))
        if not bool(ok):
            raise FloatingPointError('Invalid blind source V paths at the final prior')
        telemetry.append(data)
        return waves

    base.predict_cached(rt, project, folder, side, SimpleNamespace(readouts=readouts), teacher, controls, REUSED, READOUTS,
                        reference_run=previous.previous.RUN, case_log='LAST_STAGE_START_CASE')
    values = torch.cat(telemetry).reshape(len(stage.VIEWS), len(controls[0]), 3+len(ARMS))
    if values[..., 3:].amax().item() > EDIT_LIMIT+2.e-6:
        raise ValueError('The transferred increment exceeded the registered limit')
    write(folder/'geometry.json', dict(columns=['relative_start_shift', 'prior_share', 'cg_share', *ARMS],
        quantiles=['p50', 'p95', 'maximum'],
        views={scene: torch.quantile(value, value.new_tensor([.5, .95, 1.]), dim=0).T.tolist()
               for scene, value in zip(stage.VIEWS, values, strict=True)}))


def frozen(root, side, code):
    f = read(root/side/'fit.json')
    if any(f.get(k) != v for k, v in proof(side, code).items()):
        raise ValueError('Expected the registered source-only last-stage shares')
    if f['fit_packets'] != stage.cache.FIT_COUNT or not f['real_cache_replay'] or not (root/side/'geometry.json').is_file():
        raise ValueError('Missing lawful fit cache or score-independent stage evidence')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt, project, root, STATUS, frozen, MODES, READOUTS, REUSED)


def dispatch(runtime):
    base.dispatch_run(runtime, spec, RUN, MODULE, STATUS, frozen, ARMS, gpus=GPUS)


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('dispatch', 'worker', 'score'):
        action = sub.add_parser(name)
        action.add_argument('runtime')
        if name == 'worker':
            action.add_argument('side', choices=tuple(GPUS))
    args = parser.parse_args(argv)
    if args.command == 'worker':
        worker(args.runtime, args.side)
    elif args.command == 'score':
        score(args.runtime)
    else:
        dispatch(args.runtime)


if __name__ == '__main__':
    main()
