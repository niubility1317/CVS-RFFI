"""Fit a source-only shared cascade of frozen stage restoration and terminal gain."""

import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_local_detail_source as tail_source
from experiments.pamf_lora_main import unified_practical_merge_replication as archive
from experiments.pamf_lora_main import unified_radial_proposal_source as recent
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_crossband_spectral_source import predict_cached
from experiments.pamf_lora_main.unified_hard_pair_curriculum import failure_sampler
from experiments.pamf_lora_main.unified_local_detail import LocalDetailFusion
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_lora_main.unified_practical_stage_tuning import PracticalStageTunedRecovery, repair_and_group_keep
from experiments.pamf_lora_main.unified_stage_tail_cascade import CascadeContext, StageTailCascade, terminal_gain
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-stage-tail-cascade-source-s2026122321-r01'
MODULE = 'experiments.pamf_lora_main.unified_stage_tail_cascade_source'
STATUS = 'SOURCE_PRACTICAL_STAGE_TAIL_CASCADE'
RECENT_COMMIT = 'c2083aaa3d00efd8ac3bbbb21fde7e48c8177aeb'
TAIL_COMMIT = recent.PARENT_COMMIT
SEED, STEPS, LR = 2026122321, 360, .00065
SPLIT_SEED, FIT_BATCH, TRUST = recent.SPLIT_SEED, recent.FIT_BATCH, recent.TRUST
GPUS = {'lora': 3, 'wisig': 1}
READOUTS = ('conditional_stage', 'stage_tail_cascade')
MODES = (*recent.MODES, *READOUTS)
lag, stage, route, read, write = recent.lag, recent.stage, recent.route, recent.read, recent.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable stage-tail source comparison')
    return rt, project, root


def load_half_stage(project, side, fixed, anchor):
    merge = archive.merge
    folder = project/'runs'/merge.RUN/side
    proof = read(folder/'fit.json')
    expected = dict(status=f'{merge.STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=archive.MERGE_COMMIT,
        source_role='U_s', steps=0, source_tx_reads=0, source_v_reads=0, target_reads=0,
        ancestors={purpose: parent for purpose, parent, _, _ in merge.SOURCES}, merge_strengths=merge.STRENGTHS, mix=.5,
        reference=route.CONTROLS[side])
    if any(proof.get(k) != v for k,v in expected.items()):
        raise ValueError('Expected the source-only half-strength stage checkpoint')
    payload = torch.load(folder/'heads.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != proof or set(payload['weights']) != set(merge.STRENGTHS):
        raise ValueError('Unmatched frozen stage payload')
    half = PracticalStageTunedRecovery(copy.deepcopy(fixed), anchor)
    half.trainable_stages().load_state_dict(payload['weights']['half_strength_merge'], strict=True)
    return half.eval().requires_grad_(False)


def load_components(project, side, fixed, anchor):
    half = load_half_stage(project, side, fixed, anchor)
    folder = project/'runs'/tail_source.RUN/side
    tail_source.fit_frozen(folder, side, TAIL_COMMIT)
    payload = torch.load(folder/'head.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != read(folder/'fit.json') or payload['proof']['split_seed'] != SPLIT_SEED:
        raise ValueError('Unmatched frozen terminal amplitude checkpoint')
    tail = LocalDetailFusion().cuda()
    tail.load_state_dict(payload['weights'], strict=True)
    return StageTailCascade(half, tail).cuda()


@torch.no_grad()
def prepare_contexts(model, frames, batch):
    result = []
    for waveform in frames:
        chunks = [model.prepare(*x) for x in zip(*(w.split(batch) for w in waveform), strict=True)]
        result.append(CascadeContext(*(torch.cat(column) for column in zip(*chunks, strict=True))))
    return tuple(result)


def select_context(cache, rows):
    return CascadeContext(*(torch.cat([x[index] for x,index in zip(column, rows, strict=True)])
                             for column in zip(*cache, strict=True)))


@torch.no_grad()
def branch_guidance(cache, train, labels, confidence, base, teacher, batch):
    groups, repairs, harms = [], [0, 0], [0, 0]
    for rows in train.split(batch):
        sample = select_context(cache[:2], (rows, rows))
        y = labels[rows].repeat(2)
        trusted = confidence[rows].repeat(2) >= TRUST
        strong = base[:, rows].reshape(2*len(rows), -1).argmax(1) == y
        logits = teacher(torch.cat((sample.staged, sample.terminal))).unflatten(0, (2, 2*len(rows)))
        if not bool(logits.isfinite().all()):
            raise FloatingPointError('Nonfinite frozen component guidance')
        correct = logits.argmax(-1) == y
        changed = ((correct != strong) & trusted).unflatten(1, (2, len(rows)))
        groups.append(changed.any(0).any(0))
        for index, hits in enumerate(correct):
            repairs[index] += int((hits & ~strong & trusted).sum())
            harms[index] += int((~hits & strong & trusted).sum())
    return torch.cat(groups), dict(repaired=dict(zip(('half','terminal'), repairs, strict=True)),
                                   harmed=dict(zip(('half','terminal'), harms, strict=True)))


@torch.no_grad()
def audit(model, contexts, held, labels, confidence, teacher, batch):
    names = ('half', 'terminal', 'fixed_cascade', *READOUTS)
    repaired, harmed = dict.fromkeys(names, 0), dict.fromkeys(names, 0)
    doses, trusted_count = [], 0
    for rows in held.split(batch):
        frame = select_context(contexts[:2], (rows, rows))
        y, trusted = labels[rows].repeat(2), confidence[rows].repeat(2) >= TRUST
        strong = teacher(frame.reference).argmax(1) == y
        fixed = frame.staged * (1. + terminal_gain(frame.reference, frame.terminal))
        variants = (frame.staged, frame.terminal, fixed, *model.render(frame))
        trusted_count += int(trusted.sum())
        for name, val in zip(names, variants, strict=True):
            pred = teacher(val).argmax(1) == y
            repaired[name] += int((pred & ~strong & trusted).sum())
            harmed[name] += int((~pred & strong & trusted).sum())
        doses.append(model.doses(frame))
    weights = torch.cat(doses).median(0).values.tolist()
    return dict(repaired=repaired, harmed=harmed, trusted_views=trusted_count, dose_medians=weights,
                holdout_scope='new_gate_fit_only; stage ancestors previously used source U')


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher):
    project, folder = Path(rt['project']), Path(rt['run_root'])/side
    frames, guidance, timings = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    model = load_components(project, side, fixed, anchor)
    wrapper = PracticalDualExchange(fixed, anchor).cuda().eval()
    wrapper.fusion = model
    sample = FusionInput(*(x[:stage.BATCH[side]] for x in frames[0]))
    native = sample.received if side=='lora' else pair(sample.received)
    with torch.no_grad():
        context = model.prepare(*sample)
        half = model.stage_branch(native)
        torch.testing.assert_close(context.staged,half if side=='lora' else complex_iq(half),rtol=0.,atol=0.)
        torch.testing.assert_close(context.terminal,model.tail.readouts(*sample)[0],rtol=0.,atol=0.)
        expected = model.render(context)[1]
        actual = wrapper(native)
        if actual.dtype!=native.dtype or actual.shape!=native.shape:
            raise ValueError('Stage-tail native format changed')
        torch.testing.assert_close(actual,expected if side=='lora' else pair(expected),rtol=1.e-5,atol=1.e-6)
    print('STAGE_TAIL_NATIVE_SMOKE',side,'PASS',flush=True)

    base, labels, confidence, _, low = guidance
    order = torch.tensor(np.random.default_rng(SPLIT_SEED).permutation(len(labels)).tolist(),
                         dtype=torch.long,device=labels.device)
    outside=len(order)//5
    held, train = order.split((outside,len(order)-outside))
    clean_positions = torch.arange(0,len(labels),5,device=labels.device)
    if len(clean_positions)!=len(frames[-1].received):
        raise ValueError('Expected the original Clean source row order')
    clean_train=(~torch.isin(clean_positions,held)).nonzero().flatten()
    batch=FIT_BATCH[side]
    started=time.monotonic()
    cache=prepare_contexts(model,frames,batch)
    informative,branch_label=branch_guidance(cache,train,labels,confidence,base,teacher,batch)
    sampler=failure_sampler(np.asarray(informative.cpu().tolist(),dtype=bool))
    torch.cuda.synchronize()
    prepared=time.monotonic()-started

    def objective(rows):
        idx=train[rows]
        clean_ids=clean_train[rows%len(clean_train)]
        values=select_context(cache,(idx,idx,clean_ids))
        n=len(rows)
        cases, clean = zip(*(wave.split((2*n,n)) for wave in model.render(values)),strict=True)
        logits=teacher(torch.cat(cases)).unflatten(0,(2,2,n))
        terms=[repair_and_group_keep(scores,base[:,idx],labels[idx],confidence[idx],low[:,idx],
                    wave.unflatten(0,(2,n)),values.reference[:-n].unflatten(0,(2,n)),clean_wave,values.reference[-n:])
               for scores,wave,clean_wave in zip(logits,cases,clean,strict=True)]
        return torch.stack([repair+.80*keep for repair,keep in terms]).mean()

    started=time.monotonic()
    policy=torch.nn.ModuleList((model.gate,model.strength))
    route.joint.optimizer.train_steps(policy,objective,labels.device,size=len(train),batch=batch,
        steps=STEPS,seed=SEED,lr=LR,label='stage-tail-cascade',dataset=side,sample_indices=sampler)
    torch.cuda.synchronize()
    optimization=time.monotonic()-started
    model.eval().requires_grad_(False)
    print('STAGE_TAIL_FIT',side,'COMPLETE',flush=True)
    started=time.monotonic()
    held_record=audit(model,cache,held,labels,confidence,teacher,batch)
    torch.cuda.synchronize()
    proof=dict(status=f'{STATUS}_WEIGHTS_FROZEN',dataset=side,source_role='U_s',code_commit=rt['code_commit'],
        source_v_reads=0,source_tx_reads=0,target_reads=0,seed=SEED,split_seed=SPLIT_SEED,steps=STEPS,
        fit_packets=len(labels),train_packets=len(train),held_packets=len(held),native_smoke=True,
        half_commit=archive.MERGE_COMMIT,tail_commit=TAIL_COMMIT,only_policy_fit=True,
        parameters=sum(p.numel() for p in policy.parameters()),parent_counterfactual=branch_label,
        holdout_audit=held_record,precompute_seconds=prepared,optimization_seconds=optimization,
        audit_seconds=time.monotonic()-started,**timings)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof,weights=policy.state_dict()),stream)
    write(folder/'fit.json',proof)
    return model


def fit_frozen(folder,side,code):
    actual=read(folder/'fit.json')
    expected=dict(status=f'{STATUS}_WEIGHTS_FROZEN',dataset=side,source_role='U_s',code_commit=code,
        source_tx_reads=0,source_v_reads=0,target_reads=0,seed=SEED,split_seed=SPLIT_SEED,steps=STEPS,
        fit_packets=stage.cache.FIT_COUNT,half_commit=archive.MERGE_COMMIT,tail_commit=TAIL_COMMIT,
        only_policy_fit=True,native_smoke=True,real_cache_replay=True)
    if any(actual.get(k)!=v for k,v in expected.items()):
        raise ValueError('Expected the complete source-only stage-tail fitting')


def worker(runtime,side):
    rt,project,root=spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(GPUS[side]):
        raise ValueError('Unexpected GPU for the stage-tail cascade')
    if not (project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Expected registered source U cache')
    numerical_policy()
    torch.manual_seed(SEED)
    source,ids,spawn=route.joint.window_screen.source_with_spawn_path(rt,side)
    fixed,teacher=route.load_model(project,side,'cuda'),route.joint.source_teacher(rt,side)
    anchor=stage.matched.stage.load_anchor(project,side)
    folder=root/side
    model=fit(rt,side,source,ids,spawn,fixed,anchor,teacher)
    fit_frozen(folder,side,rt['code_commit'])
    prior=project/'runs'/recent.RUN
    if read(prior/'state.json')['status']!=f'{recent.STATUS}_SCORED':
        raise ValueError('Expected the completed historical source readouts')
    controls=recent.frozen(prior,side,RECENT_COMMIT)
    predict_cached(rt,project,folder,side,model,teacher,controls,recent.MODES,READOUTS,
        reference_run=recent.RUN,case_log='STAGE_TAIL_SOURCE_CASE')


def frozen(root,side,code):
    fit_frozen(root/side,side,code)
    return stage.matched.frozen(root,side,code,modes=MODES,steps=STEPS,cases=stage.VIEWS,count=stage.COUNT)


def score(runtime):
    rt,project,root=spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or read(root/'state.json')['status']!=f'{STATUS}_FROZEN':
        raise ValueError('Source V truth scoring requires both complete blind matrices')
    complete={side:frozen(root,side,rt['code_commit']) for side in GPUS}
    for side,(ids,rx,days,pred,errors) in complete.items():
        truth=lag.parent.gain.validation.source_truth(project,side,ids,rx)
        comparisons={}
        for i,name in enumerate(READOUTS):
            row=('full','half_strength_merge','packet_detail_gate',*READOUTS[:i+1])
            result=summarize(pred[:,[MODES.index(k) for k in row]],truth,rx,days,row,draws=2000,seed=SEED)
            comparisons[name]=dict(scores=result,passes=lag.parent.gain.replication.panel.parent.stage.qualifies(result))
        write(root/side/'source-scores.json',dict(status=f'{STATUS}_SCORED',dataset=side,truth_last=True,
            target_reads=0,comparisons=comparisons,
            cases=stage.matched.report_cases(pred,truth,errors,modes=MODES,cases=stage.VIEWS)))


def dispatch(runtime):
    rt,_,root=spec(runtime)
    route.joint.window_screen.run_workers(runtime,run=RUN,module=MODULE,gpus=GPUS)
    atomic=route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root,side,rt['code_commit'])
        atomic(root/'state.json',dict(status=f'{STATUS}_FROZEN',target_reads=0))
        with (root/'score.log').open('x',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'score',str(runtime)],check=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        scores={side:read(root/side/'source-scores.json') for side in GPUS}
        if any(s['status']!=f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Missing independent stage-tail source scores')
    except (OSError,ValueError,subprocess.SubprocessError):
        atomic(root/'state.json',dict(status=f'{STATUS}_SCORING_FAILED',target_reads=0))
        raise
    passes={name:{side:s['comparisons'][name]['passes'] for side,s in scores.items()} for name in READOUTS}
    atomic(root/'state.json',dict(status=f'{STATUS}_SCORED',target_reads=0,truth_last=True,passes=passes))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='operation',required=True)
    for operation in ('dispatch','worker','score'):
        command=commands.add_parser(operation)
        command.add_argument('runtime',type=Path)
        if operation=='worker':
            command.add_argument('side',choices=tuple(GPUS))
    args=vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('operation')](**args)
