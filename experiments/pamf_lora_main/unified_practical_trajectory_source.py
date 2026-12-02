"""Fit and score the native trajectory correction and its same-weight endpoint control."""

import argparse
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments.pamf_lora_main import unified_refinement_tail_source as parent
from experiments.pamf_lora_main.unified_final_receiver_keep import PROTECTION_WEIGHT, ReceiverLowUrbanKeep
from experiments.pamf_lora_main.unified_final_residual_fusion import FinalFusionContext, RMS_LIMIT
from experiments.pamf_lora_main.unified_hard_pair_curriculum import failure_sampler
from experiments.pamf_lora_main.unified_practical_stage_tuning import repair_and_group_keep
from experiments.pamf_lora_main.unified_practical_trajectory import NativeTrajectoryFusion
from experiments.pamf_lora_main.unified_stage_precision_source import validate_cached
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261203-phase1-unified-practical-trajectory-source-s2026123021-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_trajectory_source'
STATUS = 'SOURCE_PRACTICAL_TRAJECTORY'
PARENT_COMMIT = 'f8bd3426d289ddf9374e1e1d33b6674e2d258dca'
GPUS = {'lora': 2, 'wisig': 5}
SEED, STEPS, LR = 2026123021, 360, .00065
REUSED = ('full', 'other', 'half_strength_merge', 'refinement_full_tail')
LOCAL_TRACE = ('raw_trace', 'realgain_coarse', 'realgain_final')
PHYSICAL_TRACE = ('raw_trace', 'physical_coarse', 'physical_step1', 'physical_step2', 'physical_step3')
TRACES = (*LOCAL_TRACE, *PHYSICAL_TRACE[1:])
ARMS = ('endpoint_correction', 'trajectory_correction')
READOUTS = (*TRACES, 'direct_replay', *ARMS)
MODES = (*REUSED, *READOUTS)
base, stage, lag, route, read = parent.base, parent.stage, parent.lag, parent.route, parent.read
write = base.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the registered native trajectory run')
    return rt, project, root


@torch.no_grad()
def source_smoke(side, model, frame, guide, teacher):
    n = stage.BATCH[side]
    packet = tuple(x[:n] for x in frame)
    raw, strong, other = packet
    native = raw if side == 'lora' else pair(raw)
    prepared, branch_ok = model.screened.prepare(raw)
    torch.testing.assert_close(prepared.reference, strong, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(prepared.alternate, other, rtol=1.e-5, atol=1.e-6)
    trace = model.trace(raw)
    physical = torch.where(model.screened.posterior_reference, strong, other)
    torch.testing.assert_close(trace.final, physical, rtol=1.e-5, atol=1.e-6)
    expected, _, _, old_ok = model.screened.fusion.readouts(*packet)
    ctx, ok = model.context(*packet, trace)
    native_output = model(native)
    if native_output.shape != native.shape or native_output.dtype != native.dtype or not bool(ok & old_ok & branch_ok):
        raise ValueError('The unrolled trace smoke changed the native IQ contract')
    torch.testing.assert_close(ctx.reference, expected, rtol=0., atol=0.)
    for output in model.head.readouts(ctx):
        torch.testing.assert_close(output, expected, rtol=0., atol=0.)
    torch.testing.assert_close(native_output if side == 'lora' else complex_iq(native_output),
                               expected, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(teacher(strong), guide[:n], rtol=1.e-5, atol=1.e-5)
    print('PRACTICAL_TRAJECTORY_SOURCE_SMOKE', side, 'PASS', flush=True)


@torch.no_grad()
def prepare_contexts(model, frames, teacher, batch):
    def extract(packed):
        received, strong, other = packed.unbind(0)
        context, valid = model.context(received, strong, other, model.trace(received))
        return (*context, valid)

    graph = GraphCache(extract, validator=validate_cached)
    contexts, anchor_scores = [], []
    for view, frame in enumerate(frames):
        pieces, scores = [], []
        for block in zip(*(x.split(batch) for x in frame), strict=True):
            *fields, valid = graph(torch.stack(block))
            if not bool(valid) or not all(bool(x.isfinite().all()) for x in fields):
                raise FloatingPointError('Invalid frozen trajectory inputs')
            context = FinalFusionContext(*fields)
            pieces.append(context)
            if view < 2:
                scores.append(teacher(context.reference))
        contexts.append(FinalFusionContext(*(torch.cat(part) for part in zip(*pieces, strict=True))))
        if view < 2:
            anchor_scores.append(torch.cat(scores))
    return tuple(contexts), torch.stack(anchor_scores)


@torch.no_grad()
def heldout(model, contexts, held, labels, confidence, anchor_scores, teacher, batch, arms):
    counts = {name: dict(repaired=0, harmed=0) for name in arms}
    total = 0
    for rows in held.split(batch):
        context = base.select_context(contexts[:2], (rows, rows))
        labels_now = labels[rows].repeat(2)
        trusted = confidence[rows].repeat(2) >= base.TRUST
        old = anchor_scores[:,rows].argmax(-1).flatten() == labels_now
        total += int(trusted.sum())
        for name, output in zip(arms, model.head.readouts(context), strict=True):
            hit = teacher(output).argmax(1) == labels_now
            counts[name]['repaired'] += int((hit & ~old & trusted).sum())
            counts[name]['harmed'] += int((~hit & old & trusted).sum())
            radius = (output - context.reference).abs().square().mean(-1, keepdim=True).sqrt() / context.scale
            if not bool((radius <= RMS_LIMIT + 1.e-6).all()):
                raise ValueError('The trajectory edit exceeded its native trust radius')
    return dict(trusted_views=total, paired=counts)


def fit(rt, side, frames, guide, model, teacher, *, receivers=None, arms=ARMS):
    strong_scores, labels, confidence, _, low = guide
    source_smoke(side, model, frames[0], strong_scores[0], teacher)
    order = torch.tensor(np.random.default_rng(SEED).permutation(len(labels)).tolist(), device=labels.device)
    held, train = order.split((len(order)//5, len(order) - len(order)//5))
    original_clean = torch.arange(0, len(labels), 5, device=labels.device)
    if len(original_clean) != len(frames[-1].received):
        raise ValueError('Unexpected physical order of the cached source Clean subset')
    clean_train = (~torch.isin(original_clean, held)).nonzero().flatten()
    start = time.monotonic()
    contexts, anchor_scores = prepare_contexts(model, frames, teacher, stage.BATCH[side])
    if not bool(anchor_scores.isfinite().all()):
        raise FloatingPointError('Invalid frozen direct-incumbent scores')
    use_anchor = base.choose_better_endpoint(strong_scores, anchor_scores, labels)
    safety = torch.where(use_anchor[..., None], anchor_scores, strong_scores)
    failures = ((strong_scores.argmax(-1) != labels) | (anchor_scores.argmax(-1) != labels))
    failures = failures & (confidence[None] >= base.TRUST)
    sample = failure_sampler(np.asarray(failures[:,train].any(0).cpu().tolist(), dtype=bool))
    guard = None if receivers is None else ReceiverLowUrbanKeep(
        receivers, train, labels, confidence, low, strong_scores, anchor_scores, seed=SEED+2, trust=base.TRUST,
    )
    torch.cuda.synchronize()
    setup = time.monotonic() - start

    def objective(rows):
        idx = train[rows]
        clean = clean_train[rows % len(clean_train)]
        size = len(rows)
        context = base.select_context(contexts, (idx, idx, clean))
        main, clean_out = zip(*(x.split((2*size, size)) for x in model.head.readouts(context)), strict=True)
        if guard is None:
            logits = teacher(torch.cat(main))
        else:
            guard_rows = guard.draw()
            extra = model.head.readouts(guard.context(contexts, guard_rows))
            logits, guard_logits = teacher(torch.cat((*main, *extra))).split(
                (len(arms)*2*size, len(arms)*len(guard_rows)),
            )
        logits = logits.unflatten(0, (len(arms), 2, size))
        protected = torch.where(use_anchor[:,idx].reshape(-1,1), context.reference[:-size], context.staged[:-size])
        target_wave = protected.unflatten(0, (2, size))
        terms = [repair_and_group_keep(result, safety[:,idx], labels[idx], confidence[idx], low[:,idx],
                 wave.unflatten(0, (2,size)), target_wave, quiet, context.reference[-size:])
                 for result, wave, quiet in zip(logits, main, clean_out, strict=True)]
        loss = torch.stack([repair + .85*keep for repair,keep in terms]).mean()
        if guard is not None:
            penalty = [guard.loss(x, guard_rows) for x in guard_logits.unflatten(0, (len(arms), len(guard_rows)))]
            loss = loss + PROTECTION_WEIGHT * torch.stack(penalty).mean()
        return loss

    start = time.monotonic()
    route.joint.optimizer.train_steps(model.head, objective, labels.device, size=len(train), batch=base.FIT_BATCH[side],
        steps=STEPS, seed=SEED, lr=LR, label='native-trajectory', dataset=side, sample_indices=sample)
    torch.cuda.synchronize()
    train_seconds = time.monotonic() - start
    model.eval().requires_grad_(False)
    audit = heldout(model, contexts, held, labels, confidence, anchor_scores, teacher, stage.BATCH[side], arms)
    proof = dict(fit_packets=len(labels), train_packets=len(train), held_packets=len(held),
                 context_seconds=setup, optimization_seconds=train_seconds, holdout=audit)
    if guard is not None:
        proof['receiver_protection'] = dict(weight=PROTECTION_WEIGHT, pools=guard.counts)
    return proof


def immutable_proof(side, code):
    return dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code,
                source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                steps=STEPS, seed=SEED, native_smoke=True, reference=route.CONTROLS[side],
                direct_parent=parent.RUN, direct_commit=PARENT_COMMIT, radius=RMS_LIMIT)


def scored_controls(project, side):
    root = project/'runs'/parent.RUN
    parent.audit.terminal(root, parent.STATUS)
    ids, rx, days, predictions, waveform = parent.frozen(root, side, PARENT_COMMIT)
    cols = [parent.MODES.index(key) for key in REUSED]
    return ids, rx, days, predictions[:,cols], waveform[:,cols]


def selected_readouts(model, packed):
    raw, strong, other = packed.unbind(0)
    trace = model.trace(raw)
    ctx, ok = model.context(raw, strong, other, trace)
    local = torch.where(model.screened.posterior_reference, other, strong)
    packet = model.screened.model.packet.prepare_coarse(raw, static_band=True)
    local_coarse = packet.waveform * packet.packet_scale
    off, on = model.head.readouts(ctx)
    waves = (raw, local_coarse, local, *trace[:4], ctx.reference, off, on)
    return (*waves, ok & torch.stack([x.isfinite().all() for x in waves]).all())


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for native trajectory fit')
    base.numerical_policy()
    torch.manual_seed(SEED)
    data, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    teacher = route.joint.source_teacher(rt, side)
    model = NativeTrajectoryFusion(parent.make_model(project, side, fixed, anchor)).cuda()
    folder = root/side
    frames, guide, timings = lag.prepare(rt, side, data, ids, spawn, fixed, anchor, teacher, folder)
    trained = fit(rt, side, frames, guide, model, teacher)
    proof = dict(immutable_proof(side, rt['code_commit']), **trained, **timings,
                 parameters=sum(p.numel() for p in model.head.parameters()), masked_support_fit=True)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.head.state_dict()), stream)
    write(folder/'fit.json', proof)
    print('PRACTICAL_TRAJECTORY_WEIGHTS_FROZEN', side, flush=True)
    graph = GraphCache(lambda packed: selected_readouts(model, packed), validator=validate_cached)
    with torch.no_grad():
        packed = torch.stack(tuple(x[:stage.BATCH[side]] for x in frames[0]))
        expected = selected_readouts(model, packed)
        observed = graph(packed)
        raw = packed[0]
        native = raw if side == 'lora' else pair(raw)
        deployed = model(native)
        deployed = deployed if side == 'lora' else complex_iq(deployed)
        torch.testing.assert_close(deployed, expected[-2], rtol=1.e-5, atol=1.e-6)
        if not bool(expected[-1] & observed[-1]):
            raise FloatingPointError('Invalid real-weight trajectory replay')
        for actual, before in zip(observed[:-1], expected[:-1], strict=True):
            torch.testing.assert_close(actual, before, rtol=1.e-5, atol=1.e-6)
    print('PRACTICAL_TRAJECTORY_NATIVE_REPLAY', side, 'PASS', flush=True)
    del frames, guide

    def readouts(received, strong, other):
        *waves, valid = graph(torch.stack((received,strong,other)))
        if not bool(valid):
            raise FloatingPointError('Invalid trajectory-restored native prediction')
        return waves

    base.predict_cached(rt, project, folder, side, SimpleNamespace(readouts=readouts), teacher,
                        scored_controls(project, side), REUSED, READOUTS, reference_run=parent.RUN,
                        case_log='PRACTICAL_TRAJECTORY_CASE')


def frozen(root, side, code):
    actual = read(root/side/'fit.json')
    if any(actual.get(k) != v for k,v in immutable_proof(side, code).items()):
        raise ValueError('Expected weights fitted only on lawfully paired native source data')
    if actual['fit_packets'] != stage.cache.FIT_COUNT or not actual['masked_support_fit'] or not actual['real_cache_replay']:
        raise ValueError('The trajectory candidate did not use the complete matched fit')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def diagnose(_, ids, rx, predicted, truth):
    hit = predicted == truth[None,None,:]

    def paired(name, reference, mask):
        candidate, before = hit[:,MODES.index(name),mask], hit[:,MODES.index(reference),mask]
        repaired, harmed = (candidate & ~before).sum(-1), (~candidate & before).sum(-1)
        return dict(correct=candidate.sum(-1).tolist(), repaired=repaired.tolist(), harmed=harmed.tolist(),
                    net=(repaired-harmed).tolist(), count=int(mask.sum()))

    def rows(mask):
        transitions = dict()
        for path in (LOCAL_TRACE, PHYSICAL_TRACE):
            transitions.update({after:paired(after,before,mask) for before,after in zip(path,path[1:])})
        return transitions

    all_rows = np.ones(len(ids), dtype=bool)
    direct_changes = np.count_nonzero(predicted[:,MODES.index('direct_replay')] !=
                                     predicted[:,MODES.index('refinement_full_tail')], axis=1).tolist()
    return dict(physical_packets=len(ids), views=list(stage.VIEWS), direct_replay_decision_changes=direct_changes,
                overall=rows(all_rows), by_receiver={str(x):rows(rx==x) for x in np.unique(rx)},
                by_transmitter={str(x):rows(truth==x) for x in np.unique(truth)})


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt, project, root, STATUS, frozen, MODES, ARMS, REUSED, diagnostics=diagnose)


def dispatch(runtime):
    base.dispatch_run(runtime, spec, RUN, MODULE, STATUS, frozen, ARMS, gpus=GPUS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','worker','score'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'score':score}[args.pop('action')](**args)
