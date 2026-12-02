"""Fit a single IQ-only signed dose policy from counterfactual source decisions."""

import argparse
import os
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from experiments.pamf_lora_main import unified_shift_consensus_source as shift
from experiments.pamf_lora_main.unified_final_residual_fusion import RMS_LIMIT
from experiments.pamf_lora_main.unified_shift_consensus import NativeShiftConsensus
from experiments.pamf_lora_main.unified_signed_shift import (
    HARM_COST, NativeSignedShift, action_features, choose_dose, signed_utility,
)
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-signed-shift-source-s2026122411-r01'
MODULE = 'experiments.pamf_lora_main.unified_signed_shift_source'
STATUS = 'SOURCE_PRACTICAL_SIGNED_SHIFT'
PARENT_COMMIT = 'd2455e4338f4b88457774a3ce4b773b2ec2557da'
READOUTS = ('signed_shift','positive_shift')
MODES = (*shift.MODES,*READOUTS)
CONTROLS = ('full','other','half_strength_merge','receiver_radial','receiver_complex',*shift.READOUTS)
base, read, stage, route, lag, GPUS = shift.base, shift.read, shift.stage, shift.route, shift.lag, shift.GPUS
SEED, STEPS, LR, BATCH = 2026122411, 240, .001, 192
THRESHOLDS = (0., .01, .025, .05, .10, .20, 1.)


class SourceActions(NamedTuple):
    features: torch.Tensor
    events: torch.Tensor
    physical: torch.Tensor
    confidence: torch.Tensor
    low: torch.Tensor
    clean: torch.Tensor


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable signed correction run')
    return rt, project, root


def paired_events(shifted_logits, base_logits, labels):
    correct = shifted_logits.argmax(-1) == labels[:, None]
    original = base_logits.argmax(-1) == labels
    return torch.stack((correct & ~original[:, None], ~correct & original[:, None]), dim=-1)


def counts(events, low, clean, mask):
    available = events & mask[:, None]
    repairs, harms = available.unbind(-1)
    return dict(repaired=int(repairs.sum()), harmed=int(harms.sum()),
                low_net=int((repairs&low).sum() - (harms&low).sum()),
                clean_net=int((repairs&clean).sum() - (harms&clean).sum()), selected=int(mask.sum()))


def calibrate(utility, data, held, *, positive_only):
    events, low, clean = data.events[held], data.low[held], data.clean[held]
    utility = utility[held]
    ledger = []
    for threshold in THRESHOLDS:
        dose = choose_dose(utility, threshold, positive_only=positive_only)
        row = torch.arange(len(dose), device=dose.device)
        result = counts(events[row, (dose > 0).long()], low, clean, dose != 0.)
        ledger.append(dict(threshold=threshold, negative=int((dose < 0).sum()), **result))
    admissible = [row for row in ledger if min(row['clean_net'], row['low_net']) >= 0]
    chosen = max(admissible, key=lambda row: (row['repaired'] - HARM_COST*row['harmed'],
                 row['low_net'], -row['harmed'], row['threshold']))
    return chosen, ledger


@torch.no_grad()
def prepare(rt, project, side, ids, model, teacher):
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    contract = lag.cache_contract(side,fit_ids,rt['frozen_sources'])
    frames, guidance, _ = lag.load_cache(project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt',
                                         contract,'cpu')
    base_logits, labels, confidence, _, low = (value.cuda() for value in guidance)
    idx = torch.arange(len(labels), device=labels.device)
    graph = GraphCache(lambda stacked:model.consensus.cached_readouts(*stacked.unbind(0)),
                       validator=base.previous.precision.validate_cached)
    matrices = []
    batch = stage.BATCH[side]
    for view, (frame, physical) in enumerate(zip(frames,(idx,idx,idx[::5]),strict=True)):
        if len(frame.received) != len(physical):
            raise ValueError('Source counterfactual view has different original physical order')
        for start in range(0, len(physical), batch):
            rows = slice(start,start+batch)
            raw, reference, alternate = (value[rows].cuda() for value in frame)
            proposal, _, valid = graph(torch.stack((raw,reference,alternate)))
            if not bool(valid):
                raise FloatingPointError('Invalid frozen signed shift proposal')
            reverse = reference - (proposal - reference)
            source = physical[rows]
            zero = teacher(reference) if view == 2 else base_logits[view,source]
            logits = teacher(torch.cat((reverse,proposal))).unflatten(0,(2,len(raw))).transpose(0,1)
            if not bool(logits.isfinite().all() & zero.isfinite().all()):
                raise FloatingPointError('Invalid counterfactual source classifier scores')
            scene = torch.zeros_like(source, dtype=torch.bool) if view == 2 else low[view,source]
            matrices.append(SourceActions(action_features(raw,reference,alternate,proposal),
                paired_events(logits,zero,labels[source]), source, confidence[source], scene,
                torch.full_like(scene, view == 2)))
    return SourceActions(*(torch.cat(col) for col in zip(*matrices,strict=True)))


def fit(rt, project, side, ids, model, teacher):
    started = time.monotonic()
    data = prepare(rt,project,side,ids,model,teacher)
    order = torch.tensor(np.random.default_rng(base.SEED).permutation(stage.cache.FIT_COUNT).tolist(),
                         device=data.physical.device)
    holdout, train = order.split((len(order)//5, len(order)-len(order)//5))
    trusted = data.confidence >= base.TRUST
    fit_rows = (torch.isin(data.physical,train) & trusted).nonzero().flatten()
    held = (torch.isin(data.physical,holdout) & trusted).nonzero().flatten()
    preparation = time.monotonic() - started

    def objective(rows):
        index = fit_rows[rows]
        prediction = model.head(data.features[index])
        loss = F.binary_cross_entropy_with_logits(prediction,data.events[index].to(prediction.dtype),reduction='none')
        weights = 1. + .5*data.low[index] + .5*data.clean[index]
        return (loss.mean(dim=(1,2))*weights).sum()/weights.sum()

    started = time.monotonic()
    route.joint.optimizer.train_steps(model.head,objective,data.features.device,size=len(fit_rows),batch=BATCH,
        steps=STEPS,seed=SEED,lr=LR,label='signed-shift',dataset=side)
    model.eval().requires_grad_(False)
    torch.cuda.synchronize()
    training = time.monotonic() - started
    with torch.no_grad():
        utility = signed_utility(model.head(data.features))
        if not bool(utility.isfinite().all()):
            raise FloatingPointError('Invalid learned signed decision scores')
        selected = [calibrate(utility,data,held,positive_only=value) for value in (False,True)]
        model.thresholds.copy_(torch.tensor([result[0]['threshold'] for result in selected],device=model.thresholds.device))
        events = data.events[held]
        repairs, harms = events.unbind(-1)
        low = data.low[held]
        diagnostic = dict(trusted_views=len(held), reverse_repairs=int(repairs[:,0].sum()),
            forward_repairs=int(repairs[:,1].sum()), reverse_harms=int(harms[:,0].sum()),
            forward_harms=int(harms[:,1].sum()), opposite_only_repairs=int((repairs[:,0]&~repairs[:,1]).sum()),
            low_opposite_only=int((repairs[:,0]&~repairs[:,1]&low).sum()))
    return dict(train_packets=len(train),held_packets=len(holdout),fit_rows=len(fit_rows),held_rows=len(held),
         parameters=sum(p.numel() for p in model.head.parameters()), training_seconds=training,
         precompute_seconds=preparation, holdout=diagnostic,
         calibration={name:dict(chosen=s,grid=grid) for name,(s,grid) in zip(READOUTS,selected,strict=True)})


def contract(code, side):
    return dict(status=f'{STATUS}_FROZEN',source_role='U_s',native_smoke=True,code_commit=code,dataset=side,
                source_tx_reads=0,source_v_reads=0,target_reads=0,steps=STEPS,seed=SEED,
                parent_commit=PARENT_COMMIT,fit_packets=stage.cache.FIT_COUNT,rms_limit=RMS_LIMIT)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for signed native fusion')
    base.numerical_policy()
    torch.manual_seed(SEED)
    source, ids, _ = route.joint.window_screen.source_with_spawn_path(rt,side)
    fixed, teacher = route.load_model(project,side,'cuda'), route.joint.source_teacher(rt,side,differentiable=False)
    anchor = stage.matched.stage.load_anchor(project,side)
    consensus = NativeShiftConsensus(fixed,anchor).cuda().eval().requires_grad_(False)
    shift.smoke(rt,project,side,ids,consensus,teacher)
    model = NativeSignedShift(consensus).cuda()
    result = fit(rt,project,side,ids,model,teacher)
    smoke_output(side, model, source, ids)
    folder = root/side
    proof = dict(contract(rt['code_commit'],side),**result)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof,weights=model.head.state_dict(),thresholds=model.thresholds.cpu()),stream)
    base.write(folder/'fit.json',proof)
    origin = project/'runs'/shift.RUN
    if read(origin/'state.json')['status'] != f'{shift.STATUS}_SCORED':
        raise ValueError('Expected the frozen matched signed-direction controls')
    controls = shift.frozen(origin,side,PARENT_COMMIT)
    base.predict(rt,project,folder,side,model,teacher,controls,shift.MODES,READOUTS,
                 reference_run=shift.RUN,case_log='SIGNED_SHIFT_SOURCE_CASE')


@torch.no_grad()
def smoke_output(side, model, source, ids):
    width = stage.BATCH[side]
    sample = route.joint.source_io.unit_iq(route.joint.source_io.packet_arrays(source,np.asarray(ids)[:width],side))
    native = sample if side == 'lora' else pair(sample)
    branches, valid = model.consensus.strong.model.accelerated_branches(sample)
    full, other = ((branches.local,branches.posterior) if model.consensus.strong.anchor == 1 else
                   (branches.posterior,branches.local))
    signed, _, okay = model.cached_readouts(sample,full,other)
    output = model(native)
    if not bool(valid & okay) or output.dtype != native.dtype or output.shape != native.shape:
        raise ValueError('Expected matched native signed deployment output')
    torch.testing.assert_close(output,signed if side == 'lora' else pair(signed),rtol=1.e-5,atol=1.e-6)
    print('SIGNED_SHIFT_SOURCE_SMOKE',side,'PASS',flush=True)


def frozen(root, side, code):
    proof = read(root/side/'fit.json')
    if any(proof.get(k) != v for k,v in contract(code,side).items()):
        raise ValueError('Expected frozen signed decision scores and lawful source calibration')
    return stage.matched.frozen(root,side,code,modes=MODES,steps=STEPS,cases=stage.VIEWS,count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt,project,root,STATUS,frozen,MODES,READOUTS,CONTROLS)


def dispatch(runtime):
    base.dispatch_run(runtime,spec,RUN,MODULE,STATUS,frozen,READOUTS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','worker','score'):
        command = commands.add_parser(action)
        command.add_argument('runtime',type=Path)
        if action == 'worker':
            command.add_argument('side',choices=tuple(GPUS))
    args=vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
