"""Fit and evaluate final-prior fusion with an equal-edit-size physical control."""

import argparse
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments.pamf_lora_main import unified_practical_trajectory_factor_source as previous
from experiments.pamf_lora_main.unified_final_receiver_keep import PROTECTION_WEIGHT, ReceiverLowUrbanKeep
from experiments.pamf_lora_main.unified_final_receiver_keep_source import receiver_ids
from experiments.pamf_lora_main.unified_final_residual_fusion import RMS_LIMIT
from experiments.pamf_lora_main.unified_hard_pair_curriculum import failure_sampler
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_practical_final_prior import FinalPriorContext, NativeFinalPriorFusion, match_edit_size
from experiments.pamf_lora_main.unified_practical_stage_tuning import repair_and_group_keep
from experiments.pamf_lora_main.unified_stage_precision_source import validate_cached
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261203-phase1-unified-practical-final-prior-source-s2026123041-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_final_prior_source'
STATUS = 'SOURCE_PRACTICAL_FINAL_PRIOR'
PREVIOUS_COMMIT = '619781d1179eb18eb403e008dc83738730feef42'
GPUS = {'lora': 2, 'wisig': 7}
SEED, STEPS, LR = 2026123041, 360, .00065
REUSED = ('full', 'other', 'half_strength_merge', 'refinement_full_tail', 'factor_directions')
ARMS = ('prior_transfer', 'solve_transfer')
DOSE = ('prior_equal_dose', 'solve_equal_dose')
READOUTS = (*ARMS, *DOSE)
MODES = (*REUSED, *READOUTS)
base, stage, lag, route, read, write = previous.base, previous.stage, previous.lag, previous.route, previous.read, previous.write
parent = previous.prior.parent


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the registered final-prior source run')
    return rt, project, root


def pack_context(model, packed):
    received, strong, other = packed.unbind(0)
    step, final = model.trajectory_end(received)
    context, valid = model.context(received, strong, other, step, final)
    return (*context, valid)


@torch.no_grad()
def source_smoke(model, side, frames, teacher, archived_strong):
    n = stage.BATCH[side]
    packet = torch.stack(tuple(x[:n] for x in frames))
    received, strong, other = packet.unbind(0)
    native = received if side == 'lora' else pair(received)
    step, final = model.trajectory_end(received)
    physical = torch.where(model.screened.posterior_reference, strong, other)
    torch.testing.assert_close(step.measurement.scale * final, physical, rtol=1.e-5, atol=1.e-6)
    ctx, valid = model.context(received, strong, other, step, final)
    expected, _, _, parent_ok = model.screened.fusion.readouts(received, strong, other)
    torch.testing.assert_close(ctx.reference, expected, rtol=0., atol=0.)
    for wave in model.render(ctx):
        torch.testing.assert_close(wave, expected, rtol=0., atol=0.)
    output = model(native)
    if output.dtype != native.dtype or output.shape != native.shape or not bool(valid & parent_ok):
        raise ValueError('Invalid source smoke for the native calibrated prior')
    torch.testing.assert_close(output if side == 'lora' else complex_iq(output), expected, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(teacher(strong), archived_strong[:n], rtol=1.e-5, atol=1.e-5)
    print('PRACTICAL_FINAL_PRIOR_SOURCE_SMOKE', side, 'PASS', flush=True)


@torch.no_grad()
def source_contexts(model, frames, teacher, batch):
    graph = GraphCache(lambda x: pack_context(model, x), validator=validate_cached)
    contexts, scores = [], []
    for view, frame in enumerate(frames):
        parts, logits = [], []
        for given in zip(*(x.split(batch) for x in frame), strict=True):
            *data, valid = graph(torch.stack(given))
            if not bool(valid):
                raise FloatingPointError('Invalid calibrated source prior frame')
            state = FinalPriorContext(*data)
            parts.append(state)
            if view < 2:
                logits.append(teacher(state.reference))
        contexts.append(FinalPriorContext(*(torch.cat(tensors) for tensors in zip(*parts, strict=True))))
        if view < 2:
            scores.append(torch.cat(logits))
    if not all(bool(s.isfinite().all()) for s in scores):
        raise FloatingPointError('Invalid direct-source teacher guidance')
    return tuple(contexts), torch.stack(scores)


def select(contexts, index):
    return FinalPriorContext(*(torch.cat([value[rows] for value,rows in zip(tensors,index,strict=True)])
                               for tensors in zip(*contexts,strict=True)))


@torch.no_grad()
def heldout(model, contexts, anchor_logits, rows, labels, confidence, teacher, batch):
    counts = {arm:dict(repaired=0,harmed=0) for arm in ARMS}
    for part in rows.split(batch):
        c = select(contexts[:2], (part,part))
        truth = labels[part].repeat(2)
        trusted = confidence[part].repeat(2) >= base.TRUST
        before = anchor_logits[:,part].argmax(-1).flatten() == truth
        for arm,wave in zip(ARMS,model.render(c),strict=True):
            same = teacher(wave).argmax(-1) == truth
            counts[arm]['repaired'] += int((same & ~before & trusted).sum())
            counts[arm]['harmed'] += int((~same & before & trusted).sum())
    return counts


def fit(side, model, frames, guide, teacher, receivers):
    original, labels, confidence, _, low = guide
    source_smoke(model, side, frames[0], teacher, original[0])
    rng = np.random.default_rng(SEED)
    order = torch.tensor(rng.permutation(len(labels)).tolist(), device=labels.device)
    held, train = order.split((len(order)//5,len(order)-len(order)//5))
    positions = torch.arange(0,len(labels),5,device=labels.device)
    if len(positions) != len(frames[-1].received):
        raise ValueError('Expected physical source Clean subset in order')
    quiet = (~torch.isin(positions, held)).nonzero().flatten()
    start = time.monotonic()
    cache, anchor_logits = source_contexts(model, frames, teacher, stage.BATCH[side])
    select_anchor = base.choose_better_endpoint(original, anchor_logits, labels)
    protected = torch.where(select_anchor[...,None], anchor_logits, original)
    errors = ((original.argmax(-1) != labels) | (anchor_logits.argmax(-1) != labels))
    sample = failure_sampler(np.asarray((errors[:,train] & (confidence[None,train] >= base.TRUST)).any(0).cpu().tolist()))
    guard = ReceiverLowUrbanKeep(receivers, train, labels, confidence, low, original, anchor_logits,
                                 seed=SEED+2, trust=base.TRUST)
    torch.cuda.synchronize()
    prepared = time.monotonic() - start

    def objective(rows):
        idx = train[rows]
        clean_ids = quiet[rows % len(quiet)]
        n = len(rows)
        guard_rows = guard.draw()
        mixed = select(cache,(idx,idx,clean_ids))
        mask = guard.view[guard_rows].bool()
        fragile = FinalPriorContext(*(torch.where(mask.view(-1,*([1]*(x.ndim-1))),y[guard_rows],x[guard_rows])
                                     for x,y in zip(*cache[:2],strict=True)))
        joint = FinalPriorContext(*(torch.cat((x,y)) for x,y in zip(mixed,fragile,strict=True)))
        output = [w.split((2*n,n,len(guard_rows))) for w in model.render(joint)]
        logits = teacher(torch.cat([x[0] for x in output] + [x[2] for x in output]))
        noisy, fragile_logits = logits.split((len(ARMS)*2*n,len(ARMS)*len(guard_rows)))
        targets = torch.where(select_anchor[:,idx].reshape(-1,1), mixed.reference[:2*n],mixed.strong[:2*n])
        terms = [repair_and_group_keep(scores,protected[:,idx],labels[idx],confidence[idx],low[:,idx],
                   waves[0].unflatten(0,(2,n)),targets.unflatten(0,(2,n)),waves[1],mixed.reference[-n:])
                 for scores,waves in zip(noisy.unflatten(0,(len(ARMS),2,n)),output,strict=True)]
        part = torch.stack([repair + .85*keep for repair,keep in terms]).mean()
        keep = torch.stack([guard.loss(x,guard_rows) for x in fragile_logits.unflatten(0,(len(ARMS),len(guard_rows)))]).mean()
        return part + PROTECTION_WEIGHT * keep

    start = time.monotonic()
    route.joint.optimizer.train_steps(model.head, objective, labels.device, size=len(train), batch=base.FIT_BATCH[side],
        steps=STEPS,seed=SEED,lr=LR,label='native-final-prior',dataset=side,sample_indices=sample)
    torch.cuda.synchronize()
    seconds = time.monotonic()-start
    model.eval().requires_grad_(False)
    audit = heldout(model,cache,anchor_logits,held,labels,confidence,teacher,stage.BATCH[side])
    return dict(fit_packets=len(labels),train_packets=len(train),held_packets=len(held),
                context_seconds=prepared,optimization_seconds=seconds,holdout=audit,
                protection=dict(weight=PROTECTION_WEIGHT,pools=guard.counts))


def combined_controls(project, side):
    source = project/'runs'/previous.RUN
    parent.audit.terminal(source, previous.STATUS)
    ids, rx, days, predictions, waveform = previous.frozen(source, side, PREVIOUS_COMMIT)
    order = [previous.MODES.index(key) for key in REUSED]
    return ids,rx,days,predictions[:,order],waveform[:,order]


def case(model, packed):
    *data, valid = pack_context(model, packed)
    context = FinalPriorContext(*data)
    raw,solved = model.render(context)
    small_raw,small_solve = match_edit_size(context.reference,raw,solved)
    waves = (raw,solved,small_raw,small_solve)
    changes = torch.stack([(x-context.reference).abs().square().mean(-1).sqrt()
                        for x in waves],1) / rms(context.reference)
    return (*waves,context.reference,changes,valid & changes.isfinite().all())


def fit_proof(side,code):
    return dict(status=f'{STATUS}_WEIGHTS_FROZEN',dataset=side,code_commit=code,seed=SEED,steps=STEPS,
        source_role='U_s',source_tx_reads=0,source_v_reads=0,target_reads=0,native_smoke=True,
        native_prior_steps=2,previous_commit=PREVIOUS_COMMIT,anchor_commit=previous.prior.PARENT_COMMIT,
        receiver_power_features=True,limit=RMS_LIMIT)


def worker(runtime,side):
    rt,project,root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for the final-prior experiment')
    base.numerical_policy()
    torch.manual_seed(SEED)
    source,ids,spawn = route.joint.window_screen.source_with_spawn_path(rt,side)
    receivers = receiver_ids(project,side,ids)
    fixed = route.load_model(project,side,'cuda')
    anchor = stage.matched.stage.load_anchor(project,side)
    teacher = route.joint.source_teacher(rt,side)
    model = NativeFinalPriorFusion(parent.make_model(project,side,fixed,anchor)).cuda()
    folder = root/side
    frames,guide,timings = lag.prepare(rt,side,source,ids,spawn,fixed,anchor,teacher,folder)
    trained = fit(side,model,frames,guide,teacher,receivers)
    proof = dict(fit_proof(side,rt['code_commit']),**trained,**timings,
                 parameters=sum(p.numel() for p in model.head.parameters()))
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof,weights=model.head.state_dict()),stream)
    write(folder/'fit.json',proof)
    print('PRACTICAL_FINAL_PRIOR_WEIGHTS_FROZEN',side,flush=True)
    graph = GraphCache(lambda packed:case(model,packed),validator=validate_cached)
    with torch.no_grad():
        packet = torch.stack(tuple(x[:stage.BATCH[side]] for x in frames[0]))
        eager, replay = case(model,packet), graph(packet)
        native = packet[0] if side=='lora' else pair(packet[0])
        deployed = model(native)
        if not bool(eager[-1] & replay[-1]) or deployed.shape!=native.shape or deployed.dtype!=native.dtype:
            raise ValueError('Invalid final-prior graph or native deployment')
        torch.testing.assert_close(deployed if side=='lora' else complex_iq(deployed),eager[1],rtol=1.e-5,atol=1.e-6)
        for x,y in zip(eager[:-1],replay[:-1],strict=True):
            torch.testing.assert_close(x,y,rtol=1.e-5,atol=1.e-6)
    print('PRACTICAL_FINAL_PRIOR_NATIVE_REPLAY',side,'PASS',flush=True)
    del frames,guide
    controls = combined_controls(project,side)
    edits = []

    def readouts(received,strong,other):
        *waves,_,change,valid = graph(torch.stack((received,strong,other)))
        if not bool(valid):
            raise FloatingPointError('Invalid calibrated native final-prior prediction')
        edits.append(change)
        return waves

    base.predict_cached(rt,project,folder,side,SimpleNamespace(readouts=readouts),teacher,controls,REUSED,READOUTS,
                        reference_run=previous.RUN,case_log='PRACTICAL_FINAL_PRIOR_CASE')
    changes = torch.cat(edits).reshape(len(stage.VIEWS),len(controls[0]),len(READOUTS))
    mismatch = (changes[...,2]-changes[...,3]).abs().amax().item()
    if mismatch > 2.e-6 or changes.amax().item() > RMS_LIMIT+2.e-6:
        raise ValueError('The realized native edit was outside the matched envelope')
    summary = {}
    for view,values in zip(stage.VIEWS,changes,strict=True):
        quantiles = torch.quantile(values,values.new_tensor([.50,.95,1.]),dim=0).transpose(0,1).tolist()
        summary[view] = dict(zip(READOUTS,quantiles,strict=True))
    write(folder/'dose.json',dict(order=['p50','p95','maximum'],views=summary,max_equal_dose_difference=mismatch))


def frozen(root,side,code):
    proof = read(root/side/'fit.json')
    if any(proof.get(k)!=v for k,v in fit_proof(side,code).items()):
        raise ValueError('Expected source-only fitted final-prior weights')
    if proof['fit_packets'] != stage.cache.FIT_COUNT or not proof['real_cache_replay'] or not (root/side/'dose.json').is_file():
        raise ValueError('Missing lawful source fit or equal-dose evidence')
    return stage.matched.frozen(root,side,code,modes=MODES,steps=STEPS,cases=stage.VIEWS,count=stage.COUNT)


def score(runtime):
    rt,project,root = spec(runtime)
    base.write_scores(rt,project,root,STATUS,frozen,MODES,READOUTS,REUSED)


def dispatch(runtime):
    base.dispatch_run(runtime,spec,RUN,MODULE,STATUS,frozen,ARMS,gpus=GPUS)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','worker','score'):
        command = actions.add_parser(action)
        command.add_argument('runtime',type=Path)
        if action=='worker':
            command.add_argument('side',choices=tuple(GPUS))
    args=vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
