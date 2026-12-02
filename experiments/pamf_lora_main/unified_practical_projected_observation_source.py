"""Matched source fits for two relative posterior solves, differing only in observation precision."""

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
from experiments.pamf_lora_main.unified_practical_projected_observation import (
    ARMS, DISCOUNT, EDIT_LIMIT, WIDTHS, DiscountedObservation, NativeProjectedObservation, ObservationContext,
)
from experiments.pamf_lora_main.unified_practical_stage_tuning import repair_and_group_keep
from experiments.pamf_lora_main.unified_stage_precision_source import validate_cached
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261203-phase1-unified-practical-projected-observation-source-s2026123063-r02'
MODULE = 'experiments.pamf_lora_main.unified_practical_projected_observation_source'
STATUS = 'SOURCE_PRACTICAL_PROJECTED_OBSERVATION'
GPUS = {'lora': 3, 'wisig': 7}
SEED, STEPS, LR = 2026123063, 720, .00065
REUSED = previous.REUSED
MODES = (*REUSED, *ARMS)
base, stage, lag, route, read, write = previous.base, previous.stage, previous.lag, previous.route, previous.read, previous.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the registered projected-observation source run')
    return rt, project, root


@torch.no_grad()
def source_smoke(side, model, source, teacher, original):
    n = stage.BATCH[side]
    observed, strong, other = (value[:n] for value in source)
    native = observed if side == 'lora' else pair(observed)
    deployed, valid = model.prepare(observed)
    cached = model.prepare_cached(observed, strong, other)
    if not bool(valid):
        raise FloatingPointError('Invalid source-only native anchor')
    torch.testing.assert_close(deployed.reference, strong, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(deployed.alternate, cached.alternate, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(teacher(strong), original[:n], rtol=1.e-5, atol=1.e-5)
    for arm, wave in zip(ARMS, model.readouts(cached), strict=True):
        torch.testing.assert_close(wave, strong, rtol=0., atol=0.)
        output = model(native, arm)
        if output.dtype != native.dtype or output.shape != native.shape:
            raise ValueError('The native restoration changed the input contract')
        torch.testing.assert_close(output if side == 'lora' else complex_iq(output), strong, rtol=1.e-5, atol=1.e-6)
    print('PROJECTED_OBSERVATION_SOURCE_SMOKE', side, 'PASS', flush=True)


@torch.no_grad()
def prepare_contexts(model, frames, batch):
    graph = GraphCache(lambda packed: model.prepare_cached(*packed.unbind(0)), validator=validate_cached)
    contexts = []
    for frame in frames:
        parts = [graph(torch.stack(chunk)) for chunk in zip(*(x.split(batch) for x in frame), strict=True)]
        contexts.append(ObservationContext(*(torch.cat(values) for values in zip(*parts, strict=True))))
    return tuple(contexts)


def select_context(contexts, indices):
    return ObservationContext(*(torch.cat([value[rows] for value, rows in zip(tensors, indices, strict=True)])
                                for tensors in zip(*contexts, strict=True)))


@torch.no_grad()
def heldout(model, cache, held, guide, teacher, batch):
    scores, labels, confidence, _, low = guide
    results = {arm: dict(repaired=0, harmed=0, low_repaired=0, low_harmed=0) for arm in ARMS}
    for selection in held.split(batch):
        context = select_context(cache[:2], (selection, selection))
        truth = labels[selection].repeat(2)
        allowed = confidence[selection].repeat(2) >= base.TRUST
        severe = low[:, selection].flatten()
        before = scores[:, selection].argmax(-1).flatten() == truth
        for arm, wave in zip(ARMS, model.readouts(context), strict=True):
            after = teacher(wave).argmax(-1) == truth
            repair = after & ~before & allowed
            harm = ~after & before & allowed
            for key, value in (('repaired', repair), ('harmed', harm),
                               ('low_repaired', repair & severe), ('low_harmed', harm & severe)):
                results[arm][key] += int(value.sum())
    return results


def fit(side, model, frames, guide, teacher, receivers):
    old, labels, confidence, _, low = guide
    source_smoke(side, model, frames[0], teacher, old[0])
    ids = route.joint.optimizer.tensor(np.random.default_rng(SEED).permutation(len(labels)), labels.device)
    held, train = ids.split((len(ids)//5, len(ids)-len(ids)//5))
    positions = torch.arange(0, len(labels), 5, device=labels.device)
    if len(positions) != len(frames[-1].received):
        raise ValueError('The held-out source Clean positions do not match the registered cache')
    quiet = (~torch.isin(positions, held)).nonzero().flatten()
    failed = ((old[:, train].argmax(-1) != labels[train]) & (confidence[None, train] >= base.TRUST)).any(0)
    sample = failure_sampler(np.asarray(failed.cpu().tolist(), dtype=np.bool_))
    start = time.monotonic()
    cache = prepare_contexts(model, frames, stage.BATCH[side])
    torch.cuda.synchronize()
    cache_time = time.monotonic() - start
    optimization = {}
    for arm in ARMS:
        guard = ReceiverLowUrbanKeep(receivers, train, labels, confidence, low, old, old,
                                     seed=SEED+2, trust=base.TRUST)

        def objective(rows):
            n = len(rows)
            source = train[rows]
            clean = quiet[rows % len(quiet)]
            fit_context = select_context(cache, (source, source, clean))
            guard_rows = guard.draw()
            fragile_context = [torch.where(guard.view[guard_rows].bool().reshape(
                                   -1, *([1]*(a.ndim-1))), b[guard_rows], a[guard_rows])
                               for a, b in zip(*cache[:2], strict=True)]
            joint = ObservationContext(*(torch.cat((a, b)) for a, b in zip(fit_context, fragile_context, strict=True)))
            restored = model.render(joint, arm)
            noisy, clean_iq, fragile = restored.split((2*n, n, len(guard_rows)))
            recovered, protected = teacher(torch.cat((noisy, fragile))).split((2*n, len(guard_rows)))
            repair, keep = repair_and_group_keep(recovered.unflatten(0, (2, n)), old[:, source], labels[source],
                confidence[source], low[:, source], noisy.unflatten(0, (2, n)),
                fit_context.reference[:2*n].unflatten(0, (2, n)), clean_iq, fit_context.reference[-n:])
            return repair + .85 * keep + PROTECTION_WEIGHT * guard.loss(protected, guard_rows)

        start = time.monotonic()
        route.joint.optimizer.train_steps(model.priors[arm], objective, labels.device, size=len(train),
            batch=base.FIT_BATCH[side], steps=STEPS, seed=SEED, lr=LR, label=arm, dataset=side, sample_indices=sample)
        torch.cuda.synchronize()
        optimization[arm] = time.monotonic() - start
    model.eval().requires_grad_(False)
    audit = heldout(model, cache, held, guide, teacher, stage.BATCH[side])
    return dict(fit_packets=len(ids), train_packets=len(train), held_packets=len(held),
                fit_context_seconds=cache_time, optimization_seconds=optimization, holdout=audit,
                receiver_protection=dict(weight=PROTECTION_WEIGHT, pools=guard.counts))


def case(model, packed):
    context = model.prepare_cached(*packed.unbind(0))
    action = context.action()
    response = action(context.reference / context.scale)
    plain, projected = (model.render(context, arm, action=action, response=response) for arm in ARMS)
    residual = context.observed - response
    weighted = DiscountedObservation(action, response).weight(residual)
    removed = 1. - (rms(weighted) / rms(residual)).square()
    edit_size = tuple((wave-context.reference).abs().square().mean(-1, keepdim=True).sqrt()
                      / rms(context.reference) for wave in (plain, projected))
    diagnostics = torch.cat((removed, *edit_size), dim=1)
    valid = plain.isfinite().all() & projected.isfinite().all() & diagnostics.isfinite().all()
    return plain, projected, diagnostics, valid


def proof(side, code):
    return dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, seed=SEED, steps=STEPS,
                source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, native_smoke=True,
                native_prior_steps=2, arms=list(ARMS), widths=list(WIDTHS), discount=DISCOUNT, edit_limit=EDIT_LIMIT)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for the projected-observation experiment')
    base.numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    receivers = receiver_ids(project, side, ids)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    teacher = route.joint.source_teacher(rt, side)
    model = NativeProjectedObservation(fixed, anchor).cuda()
    folder = root/side
    frames, guide, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    trained = fit(side, model, frames, guide, teacher, receivers)
    info = dict(proof(side, rt['code_commit']), **trained, **timings,
                trainable_parameters_per_arm=sum(p.numel() for p in model.priors[ARMS[0]].parameters()))
    with (folder/'priors.pt').open('xb') as stream:
        torch.save(dict(proof=info, state_dict=model.priors.state_dict()), stream)
    write(folder/'fit.json', info)
    print('PROJECTED_OBSERVATION_WEIGHTS_FROZEN', side, flush=True)

    graph = GraphCache(lambda packed: case(model, packed), validator=validate_cached)
    with torch.no_grad():
        packet = torch.stack(tuple(value[:stage.BATCH[side]] for value in frames[0]))
        eager, replay = case(model, packet), graph(packet)
        native = packet[0] if side == 'lora' else pair(packet[0])
        if not bool(eager[-1] & replay[-1]):
            raise ValueError('Invalid frozen restoration graph')
        for index, arm in enumerate(ARMS):
            deployed = model(native, arm)
            torch.testing.assert_close(deployed if side == 'lora' else complex_iq(deployed), eager[index],
                                       rtol=1.e-5, atol=1.e-6)
        for a, b in zip(eager[:-1], replay[:-1], strict=True):
            torch.testing.assert_close(a, b, rtol=1.e-5, atol=1.e-6)
    print('PROJECTED_OBSERVATION_NATIVE_REPLAY', side, 'PASS', flush=True)
    del frames, guide
    controls = previous.combined_controls(project, side)
    telemetry = []

    def readouts(received, strong, other):
        plain, projected, diagnostics, valid = graph(torch.stack((received, strong, other)))
        if not bool(valid):
            raise FloatingPointError('Invalid source-V projected observation restore')
        telemetry.append(diagnostics)
        return plain, projected

    base.predict_cached(rt, project, folder, side, SimpleNamespace(readouts=readouts), teacher, controls, REUSED, ARMS,
                        reference_run=previous.previous.RUN, case_log='PROJECTED_OBSERVATION_CASE')
    result = torch.cat(telemetry).reshape(len(stage.VIEWS), len(controls[0]), 3)
    if result[..., :1].amin().item() < -2.e-6 or result[..., 1:].amax().item() > EDIT_LIMIT+2.e-6:
        raise ValueError('The observed precision or waveform size violated the registered bound')
    write(folder/'observation.json', dict(columns=['removed_measurement_fraction', *ARMS],
          quantiles=['p50', 'p95', 'maximum'],
          views={scene: torch.quantile(value, value.new_tensor([.5, .95, 1.]), dim=0).T.tolist()
                 for scene, value in zip(stage.VIEWS, result, strict=True)}))


def frozen(root, side, code):
    result = read(root/side/'fit.json')
    if any(result.get(key) != value for key, value in proof(side, code).items()):
        raise ValueError('Expected the registered source-only observation weights')
    if result['fit_packets'] != stage.cache.FIT_COUNT or not result['real_cache_replay']:
        raise ValueError('Expected the matching blind source cache')
    if not (root/side/'observation.json').is_file():
        raise FileNotFoundError('Missing the independent waveform and measurement evidence')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt, project, root, STATUS, frozen, MODES, ARMS, REUSED)


def dispatch(runtime):
    base.dispatch_run(runtime, spec, RUN, MODULE, STATUS, frozen, ARMS, gpus=GPUS)


def main(argv=None):
    parser = argparse.ArgumentParser()
    kinds = parser.add_subparsers(dest='command', required=True)
    for name in ('dispatch', 'worker', 'score'):
        command = kinds.add_parser(name)
        command.add_argument('runtime')
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = parser.parse_args(argv)
    if args.command == 'worker':
        worker(args.runtime, args.side)
    elif args.command == 'score':
        score(args.runtime)
    else:
        dispatch(args.runtime)


if __name__ == '__main__':
    main()
