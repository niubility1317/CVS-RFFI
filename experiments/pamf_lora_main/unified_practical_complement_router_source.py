"""Fit and calibrate an IQ-only gate on packets disjoint from the independent branch's source fit."""

import argparse
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from experiments.pamf_lora_main import unified_practical_independent_dura_source as independent
from experiments.pamf_lora_main.unified_final_receiver_keep_source import receiver_ids
from experiments.pamf_lora_main.unified_practical_complement_router import (
    ARMS, HEADS, NO_SWITCH, READOUTS, Evidence, NativeComplementRouter, route_choices,
)
from experiments.pamf_lora_main.unified_practical_independent_dura import NativeIndependentDura
from experiments.pamf_lora_main.unified_stage_precision_source import validate_cached
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261203-phase1-unified-practical-complement-router-source-s2026123093-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_complement_router_source'
STATUS = 'SOURCE_PRACTICAL_COMPLEMENT_ROUTER'
PARENT_COMMIT = 'ad2088f72e419e00e7c4452ee9d05f34edaa470a'
GPUS = {'lora': 3, 'wisig': 7}
SEED, STEPS, BATCH = 2026123093, 240, 128
CONFIDENCE = .80
RANK_QUANTILE = .95
CALIBRATION_QUANTILES = (.75, .80, .85, .90, .93, .95, .97, .98, .99)
REUSED = independent.MODES
MODES = (*REUSED, *READOUTS)
base, stage, lag, route, read, write = independent.base, independent.stage, independent.lag, independent.route, independent.read, independent.write


class GateExamples(NamedTuple):
    evidence: Evidence
    outcomes: torch.Tensor
    receiver: torch.Tensor
    role: torch.Tensor
    clean: torch.Tensor
    trusted: torch.Tensor


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the registered native complement route run')
    return rt, project, root


def load_independent(project, side):
    directory = project/'runs'/independent.RUN/side
    fit = read(directory/'fit.json')
    if any(fit.get(k) != v for k,v in independent.proof(side, PARENT_COMMIT).items()):
        raise ValueError('The alternate checkpoint must be the fixed legal source-only run')
    payload = torch.load(directory/'model.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != fit:
        raise ValueError('Independent weights and their fit report disagree')
    with np.load(directory/'source-selection.npz', allow_pickle=False) as index:
        used = index['rows']
        if len(used) != fit['fit_packets']+fit['held_packets'] or len(np.unique(used)) != len(used):
            raise ValueError('Expected the independent source source-role index')
    model = NativeIndependentDura()
    model.load_state_dict(payload['state_dict'], strict=True)
    return model.cuda().eval().requires_grad_(False), used


def role_partition(fit_ids, receiver, used):
    kept = ~np.isin(fit_ids, used)
    role = np.full(len(fit_ids), -1, dtype=np.int64)
    rng = np.random.default_rng(SEED+1)
    for key in np.unique(receiver):
        order = rng.permutation(np.flatnonzero(kept & (receiver == key)))
        first, second = 3*len(order)//5, 4*len(order)//5
        role[order[:first]] = 0
        role[order[first:second]] = 1
        role[order[second:]] = 2
    return role


@torch.no_grad()
def source_smoke(side, model, frame, teacher, previous):
    size = stage.BATCH[side]
    raw, strong, _ = (x[:size] for x in frame)
    native = raw if side == 'lora' else pair(raw)
    output = model(native)
    if output.shape != native.shape or output.dtype != native.dtype:
        raise ValueError('The complement route changes the native IQ contract')
    torch.testing.assert_close(output if side=='lora' else complex_iq(output), strong, rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(teacher(strong), previous[:size], rtol=1.e-5, atol=1.e-5)
    print('COMPLEMENT_ROUTER_SOURCE_SMOKE', side, 'PASS', flush=True)


def proposal_case(model, packed):
    waves, values = model.proposals(packed[0], packed[1])
    return (waves, *values, waves.isfinite().all() & all_finite(values))


def all_finite(features):
    return torch.stack([x.isfinite().all() for x in features]).all()


@torch.no_grad()
def build_examples(side, model, teacher, frames, guide, physical_receivers, physical_roles):
    _, labels, confidence, _, _ = guide
    tensor = route.joint.optimizer.tensor
    receivers, roles = (tensor(x, labels.device) for x in (physical_receivers, physical_roles))
    physical = torch.arange(len(labels), device=labels.device)
    rows_per_view = (physical, physical, physical[::5])
    if len(rows_per_view[-1]) != len(frames[-1].received):
        raise ValueError('Clean cache positions must match the blind source order')
    graph = GraphCache(lambda packet: proposal_case(model, packet), validator=validate_cached)
    evidence, outcomes, group, available_roles, is_clean, trusted = [], [], [], [], [], []
    for i,(frame,indices) in enumerate(zip(frames, rows_per_view, strict=True)):
        useful = (roles[indices] >= 0).nonzero().flatten()
        for rows in useful.split(stage.BATCH[side]):
            ids = indices[rows]
            packed = torch.stack([values[rows] for values in frame])
            waves, *features, valid = graph(packed)
            if not bool(valid):
                raise FloatingPointError('Nonfinite available complement waveforms')
            logits = teacher(torch.cat(waves.unbind(1)))
            if not bool(logits.isfinite().all()):
                raise FloatingPointError('Nonfinite legal source teacher predictions')
            hits = (logits.argmax(-1).reshape(3, -1) == labels[ids]).long()
            outcomes.append((1 + hits[1:] - hits[:1]).T)
            evidence.append(features)
            group.append(receivers[ids])
            available_roles.append(roles[ids])
            is_clean.append(torch.full_like(ids, i==2, dtype=torch.bool))
            trusted.append(confidence[ids] >= CONFIDENCE)
    return GateExamples(Evidence(*(torch.cat(chunks) for chunks in zip(*evidence,strict=True))),
        *(torch.cat(tensors) for tensors in (outcomes, group, available_roles, is_clean, trusted)))


def select_evidence(features, rows):
    return Evidence(*(x[rows] for x in features))


def route_audit(data, rows, probabilities, threshold):
    selected = route_choices(probabilities, threshold)
    outcomes = data.outcomes[rows]
    direction = outcomes.gather(1, (selected-1).clamp_min(0)[:, None]).squeeze(1) - 1
    net = torch.where(selected > 0, direction, 0)
    clean = data.clean[rows]
    receivers = data.receiver[rows]
    summary = dict(routes=selected.bincount(minlength=3).tolist(), repaired=int((net == 1).sum()),
                   harmed=int((net == -1).sum()), practical_net=int(net[~clean].sum()),
                   clean_net=int(net[clean].sum()))
    summary['practical_by_receiver'] = {str(int(key)):int(net[(receivers==key) & ~clean].sum())
                                         for key in receivers[~clean].unique()}
    return summary


@torch.no_grad()
def calibrate(model, data):
    rows = ((data.role==1) & data.trusted).nonzero().flatten()
    probabilities = model.probabilities(select_evidence(data.evidence, rows))
    best = (probabilities[..., 2] - probabilities[..., 0]).amax(dim=1)
    noisy = best[~data.clean[rows]]
    candidates = torch.quantile(noisy, noisy.new_tensor(CALIBRATION_QUANTILES)).tolist() if len(noisy) else []
    rank_cut = candidates[CALIBRATION_QUANTILES.index(RANK_QUANTILE)] if candidates else NO_SWITCH
    risk_cut, best_key = NO_SWITCH, None
    for cut in sorted(set(max(0., n) for n in candidates)):
        audit = route_audit(data, rows, probabilities, cut)
        qualified_groups = audit['practical_by_receiver']
        if len(qualified_groups) != HEADS:
            continue
        receiver_net = min(qualified_groups.values())
        if audit['practical_net'] >= 3 and audit['clean_net'] >= 0 and receiver_net >= 0:
            key = (audit['practical_net'], receiver_net, cut)
            if best_key is None or key > best_key:
                risk_cut, best_key = cut, key
    cuts = (rank_cut, risk_cut)
    model.thresholds.copy_(model.thresholds.new_tensor(cuts))
    evaluated = {}
    for name, split in (('calibration',1),('holdout',2)):
        part = ((data.role==split) & data.trusted).nonzero().flatten()
        scores = model.probabilities(select_evidence(data.evidence, part))
        evaluated[name] = {key:route_audit(data, part, scores, cut) for key,cut in zip(ARMS,cuts,strict=True)}
    return dict(cuts=dict(zip(ARMS,cuts,strict=True)), calibrated_abstention=risk_cut==NO_SWITCH, **evaluated)


def fit(side, model, data, receivers):
    if len(receivers) != HEADS:
        raise ValueError('Expected the five source-receiver folds')
    start = time.monotonic()
    examples = data.evidence
    for receiver,head in zip(receivers,model.heads,strict=True):
        rx = int(receiver)
        rows = ((data.role==0) & (data.receiver!=rx) & data.trusted).nonzero().flatten()
        if len(rows) < BATCH:
            raise ValueError('Insufficient distinct trusted waveform events for a source fold')
        def objective(sample):
            physical = rows[sample]
            return F.cross_entropy(head(select_evidence(examples, physical)).reshape(-1,3),
                                   data.outcomes[physical].reshape(-1))
        route.joint.optimizer.train_steps(head, objective, rows.device,size=len(rows),batch=BATCH,steps=STEPS,
            seed=SEED+rx,lr=.001,label=f'leave_rx_{rx}',dataset=side)
    model.eval().requires_grad_(False)
    torch.cuda.synchronize()
    return dict(optimization_seconds=time.monotonic()-start, **calibrate(model,data))


def proof(side,code):
    return dict(status=f'{STATUS}_WEIGHTS_FROZEN',dataset=side,code_commit=code,seed=SEED,steps=STEPS,
        source_role='U_s',source_tx_reads=0,source_v_reads=0,target_reads=0,native_smoke=True,
        independent_run=independent.RUN,independent_code=PARENT_COMMIT,folds=HEADS,independent_source_overlap=0)


def worker(runtime, side):
    rt,project,root=spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for the complementary route')
    base.numerical_policy()
    torch.manual_seed(SEED)
    source,ids,spawn=route.joint.window_screen.source_with_spawn_path(rt,side)
    teacher=route.joint.source_teacher(rt,side)
    fixed=route.load_model(project,side,'cuda')
    anchor=stage.matched.stage.load_anchor(project,side)
    alt,used=load_independent(project,side)
    model=NativeComplementRouter(fixed,alt,anchor).cuda()
    folder=root/side
    frames,guide,timings=lag.prepare(rt,side,source,ids,spawn,fixed,anchor,teacher,folder)
    source_smoke(side,model,frames[0],teacher,guide[0][0])
    fit_ids,_=stage.cache.previous.fit_and_used(np.asarray(ids))
    receiver=receiver_ids(project,side,ids)
    roles=role_partition(fit_ids,receiver,used)
    selected=roles>=0
    if np.any(np.isin(fit_ids[selected],used)):
        raise ValueError('Gate data overlap the independent model source packets')
    with (folder/'gate-source-roles.npz').open('xb') as stream:
        np.savez(stream,ids=fit_ids[selected],receiver=receiver[selected],roles=roles[selected])
    start=time.monotonic()
    examples=build_examples(side,model,teacher,frames,guide,receiver,roles)
    torch.cuda.synchronize()
    context_seconds=time.monotonic()-start
    audit=fit(side,model,examples,np.unique(receiver))
    info=dict(proof(side,rt['code_commit']),**audit,**timings,context_seconds=context_seconds,
        fit_packets=int((roles==0).sum()),calibration_packets=int((roles==1).sum()),held_packets=int((roles==2).sum()),
        parameters=sum(p.numel() for p in model.heads.parameters()))
    with (folder/'gate.pt').open('xb') as stream:
        torch.save(dict(proof=info,heads=model.heads.state_dict(),thresholds=model.thresholds.detach().cpu()),stream)
    write(folder/'fit.json',info)
    print('COMPLEMENT_ROUTER_WEIGHTS_FROZEN',side,flush=True)

    graph=GraphCache(lambda pack:model.readouts(pack[0],pack[1]),validator=validate_cached)
    with torch.no_grad():
        packet=torch.stack([x[:stage.BATCH[side]] for x in frames[0]])
        eager,replay=model.readouts(*packet[:2]),graph(packet)
        native=packet[0] if side=='lora' else pair(packet[0])
        restored=model(native)
        if not bool(eager[-1] & replay[-1]):
            raise FloatingPointError('Invalid fitted route replay')
        torch.testing.assert_close(restored if side=='lora' else complex_iq(restored),eager[2],rtol=1.e-5,atol=1.e-6)
        for x,y in zip(eager[:-1],replay[:-1],strict=True):
            torch.testing.assert_close(x,y,rtol=1.e-5,atol=1.e-6)
    print('COMPLEMENT_ROUTER_NATIVE_REPLAY',side,'PASS',flush=True)
    del frames,guide,examples
    controls=independent.frozen(project/'runs'/independent.RUN,side,PARENT_COMMIT)
    choices=[]

    def readouts(raw,strong,other):
        quarter,ranked,protected,rank,risk,valid=graph(torch.stack((raw,strong,other)))
        if not bool(valid):
            raise FloatingPointError('Nonfinite blind source complementary readout')
        choices.append(torch.stack((rank,risk),dim=1))
        return quarter,ranked,protected

    base.predict_cached(rt,project,folder,side,SimpleNamespace(readouts=readouts),teacher,controls,REUSED,READOUTS,
        reference_run=independent.RUN,case_log='COMPLEMENT_ROUTER_CASE')
    selected=torch.cat(choices).reshape(len(stage.VIEWS),len(controls[0]),len(ARMS))
    write(folder/'routes.json', {scene:{arm:array.bincount(minlength=3).tolist()
                            for arm,array in zip(ARMS,entry.unbind(1),strict=True)}
                             for scene,entry in zip(stage.VIEWS,selected,strict=True)})


def frozen(root,side,code):
    folder=root/side
    f=read(folder/'fit.json')
    if any(f.get(k)!=v for k,v in proof(side,code).items()):
        raise ValueError('Expected the frozen disjoint-source complement gate')
    if not f['real_cache_replay'] or not (folder/'routes.json').is_file():
        raise ValueError('Missing lawful cached observations or complete route counts')
    return stage.matched.frozen(root,side,code,modes=MODES,steps=STEPS,cases=stage.VIEWS,count=stage.COUNT)


def score(runtime):
    rt,project,root=spec(runtime)
    base.write_scores(rt,project,root,STATUS,frozen,MODES,READOUTS,REUSED)


def dispatch(runtime):
    base.dispatch_run(runtime,spec,RUN,MODULE,STATUS,frozen,ARMS,gpus=GPUS)


def main(argv=None):
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('dispatch','worker','score'):
        action=sub.add_parser(name)
        action.add_argument('runtime')
        if name=='worker':
            action.add_argument('side',choices=tuple(GPUS))
    args=parser.parse_args(argv)
    if args.command=='worker':
        worker(args.runtime,args.side)
    elif args.command=='score':
        score(args.runtime)
    else:
        dispatch(args.runtime)


if __name__=='__main__':
    main()
