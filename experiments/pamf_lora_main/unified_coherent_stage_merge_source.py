"""Learn a group-wise merge of the two lawful native source stage updates."""

import argparse
import os
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np
import torch

from experiments.pamf_lora_main import unified_final_receiver_keep_source as protection
from experiments.pamf_lora_main import unified_parameter_merge_source as merge
from experiments.pamf_lora_main import unified_practical_stage_attribution as prior
from experiments.pamf_lora_main.unified_coherent_stage_merge import NativeCoherentStageMerge
from experiments.pamf_lora_main.unified_final_receiver_keep import PROTECTION_WEIGHT, ReceiverLowUrbanKeep
from experiments.pamf_lora_main.unified_hard_pair_curriculum import failure_sampler
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_stage_tuning import PracticalStageTunedRecovery, repair_and_group_keep
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-coherent-stage-merge-source-s2026122431-r01'
MODULE = 'experiments.pamf_lora_main.unified_coherent_stage_merge_source'
STATUS = 'SOURCE_PRACTICAL_COHERENT_STAGE_MERGE'
PARENT_COMMIT = '7a14291cc6bbb18a7254f11fc8b7bbb93ed86ea6'
BRANCH_COMMIT = 'ba27e7753ad79ae670aee42e3722e6c6288cf934'
SEED, STEPS, LR = 2026122431, 240, .025
READOUTS = ('agreement_group_merge','pooled_stage_merge')
PARENT_MODES = (*prior.MODES,'other')
MODES = (*PARENT_MODES,*READOUTS)
CONTROLS = ('full','other','half_strength_merge',*prior.GRAFTS)
base, read, stage, route, lag, GPUS = (
    protection.base,protection.read,protection.stage,protection.route,protection.lag,protection.GPUS
)


class StageReadouts(NamedTuple):
    grouped: torch.nn.Module
    pooled: torch.nn.Module

    def cached_readouts(self, received, reference, alternate):
        a,okay_a = self.grouped.selected(received)
        b,okay_b = self.pooled.selected(received)
        return a,b,okay_a & okay_b


def spec(runtime):
    rt = read(runtime)
    project,root = Path(rt['project']),Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable agreement-stage merge')
    return rt,project,root


@torch.no_grad()
def half_guidance(model, frames, teacher, batch):
    def selected(native):
        return model.selected(complex_iq(native) if native.ndim == 3 else native)

    graph = GraphCache(selected,validator=validate_native_iq)
    outputs,scores = [],[]
    for frame in frames:
        result,logits = [],[]
        for raw in frame.received.split(batch):
            wave,valid = graph(pair(raw) if raw.shape[-1] == 256 else raw)
            expected = teacher(wave)
            if not bool(valid & expected.isfinite().all()):
                raise FloatingPointError('Invalid frozen half-strength source decision')
            result.append(wave)
            logits.append(expected)
        outputs.append(torch.cat(result))
        scores.append(torch.cat(logits))
    return torch.stack(outputs),torch.stack(scores)


@torch.no_grad()
def smoke(side, fit, half, first, teacher, original_logits):
    batch = stage.BATCH[side]
    raw,reference,_ = (value[:batch] for value in first)
    native = raw if side == 'lora' else pair(raw)
    initial,valid = fit(raw)
    parent,valid_parent = half.selected(raw)
    if not bool(valid & valid_parent):
        raise FloatingPointError('Invalid real native half-strength initialization')
    torch.testing.assert_close(initial,parent,rtol=1.e-5,atol=1.e-6)
    torch.testing.assert_close(teacher(initial),teacher(parent),rtol=1.e-5,atol=1.e-5)
    torch.testing.assert_close(half(native),parent if side == 'lora' else pair(parent),rtol=1.e-5,atol=1.e-6)
    torch.testing.assert_close(teacher(reference),original_logits[:batch],rtol=1.e-5,atol=1.e-5)
    print('COHERENT_STAGE_SOURCE_SMOKE',side,'PASS',flush=True)


@torch.no_grad()
def held_results(models, teacher, raw, labels, confidence, full, half, batch):
    summary = {}
    for name,model in zip(READOUTS,models,strict=True):
        actual = []
        for chunk in raw.split(batch):
            wave,valid = model.selected(chunk)
            logits = teacher(wave)
            if not bool(valid & logits.isfinite().all()):
                raise FloatingPointError('Invalid native merge held-out result')
            actual.append(logits.argmax(1))
        right = torch.cat(actual)==labels
        sure = confidence>=base.TRUST
        rows = {}
        for key,scores in (('full',full),('half',half)):
            baseline = scores.argmax(1)==labels
            repaired = int((~baseline & right & sure).sum())
            harmed = int((baseline & ~right & sure).sum())
            rows[key] = dict(repaired=repaired,harmed=harmed,net=repaired-harmed)
        summary[name] = rows
    return dict(trusted=int((confidence>=base.TRUST).sum()),low_urban=summary)


def train(rt, project, side, ids, fixed, anchor, teacher):
    started = time.monotonic()
    fit_ids,_ = stage.cache.previous.fit_and_used(np.asarray(ids))
    cache = project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt'
    frames, guidance, _ = lag.load_cache(cache,lag.cache_contract(side,fit_ids,rt['frozen_sources']),'cuda')
    first,second,clean = frames
    original,labels,confidence,_,low = guidance
    half = base.archive.load_half_stage(project,side,fixed,anchor)
    fitted = NativeCoherentStageMerge(PracticalStageTunedRecovery(fixed,anchor),
               *(merge.load_update(project,source,side) for source in merge.SOURCES)).cuda()
    smoke(side,fitted,half,first,teacher,original[0])
    half_iq,logits = half_guidance(half,frames[:2],teacher,stage.BATCH[side])
    use_half = base.choose_better_endpoint(original,logits,labels)
    safe = torch.where(use_half[...,None],logits,original)
    order = torch.tensor(np.random.default_rng(base.SEED).permutation(len(labels)).tolist(),device=labels.device)
    held,train_rows = order.split((len(order)//5,len(order)-len(order)//5))
    clean_rows = torch.arange(len(labels),device=labels.device)[::5]
    if len(clean_rows) != len(clean.received):
        raise ValueError('Original Clean source order is incomplete')
    clean_fit = torch.isin(clean_rows,train_rows).nonzero().flatten()
    guard = ReceiverLowUrbanKeep(protection.receiver_ids(project,side,ids),train_rows,labels,confidence,
                                 low,original,logits,seed=SEED+1,trust=base.TRUST)
    failed = ((safe.argmax(-1) != labels) & (confidence>=base.TRUST)).any(0)
    sampler = failure_sampler(np.asarray(failed[train_rows].cpu().tolist(),dtype=bool))
    preparation = time.monotonic()-started

    def objective(rows):
        index = train_rows[rows]
        original_clean = clean_fit[rows%len(clean_fit)]
        protected = guard.draw()
        guard_raw = torch.where(guard.view[protected,None].bool(),second.received[protected],first.received[protected])
        values = torch.cat((first.received[index],second.received[index],clean.received[original_clean],guard_raw))
        waves,valid = fitted(values)
        if not bool(valid):
            raise FloatingPointError('Invalid native stage merge fit')
        count = len(index)
        perturbed,preserved,protected_iq = waves.split((2*count,count,len(protected)))
        identified,protected_logits = teacher(torch.cat((perturbed,protected_iq))).split((2*count,len(protected)))
        reference = torch.stack((first.reference[index],second.reference[index]))
        reference = torch.where(use_half[:,index,None],half_iq[:,index],reference)
        repair,keep = repair_and_group_keep(identified.unflatten(0,(2,count)),safe[:,index],labels[index],
            confidence[index],low[:,index],perturbed.unflatten(0,(2,count)),reference,
            preserved,clean.reference[original_clean])
        guard_loss = guard.loss(protected_logits[None],protected)
        return repair+.85*keep+PROTECTION_WEIGHT*guard_loss+.02*(fitted.mix()-.5).square().mean()

    started = time.monotonic()
    route.joint.optimizer.train_steps(fitted.mix,objective,labels.device,size=len(train_rows),batch=base.FIT_BATCH[side],
        steps=STEPS,seed=SEED,lr=LR,label='coherent-stage-merge',dataset=side,sample_indices=sampler)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-started
    grouped,grouped_state = fitted.folded()
    pooled,pooled_state = fitted.folded(pooled=True)
    with torch.no_grad():
        sample = first.received[:stage.BATCH[side]]
        actual,valid = fitted(sample)
        folded,valid_folded = grouped.selected(sample)
        if not bool(valid & valid_folded):
            raise FloatingPointError('Invalid folded real-source stage merge')
        torch.testing.assert_close(actual,folded,rtol=0,atol=0)
        native = sample if side=='lora' else pair(sample)
        for model in (grouped,pooled):
            result,okay = model.selected(sample)
            output = model(native)
            if not bool(okay) or output.shape != native.shape or output.dtype != native.dtype:
                raise ValueError('Folded merge changed the native shape')
            torch.testing.assert_close(output,result if side=='lora' else pair(result),rtol=1.e-5,atol=1.e-6)
    raw = torch.where(low[1,held,None],second.received[held],first.received[held])
    event = held_results((grouped,pooled),teacher,raw,labels[held],confidence[held],
          original[guard.view[held],held],logits[guard.view[held],held],stage.BATCH[side])
    proof = dict(train_packets=len(train_rows),held_packets=len(held),group_occupancy=fitted.counts.tolist(),
        coefficients=fitted.mix().detach().tolist(),parameters=fitted.mix.logits.numel(),
        precompute_seconds=preparation,training_seconds=elapsed,holdout=event)
    return StageReadouts(grouped,pooled),(grouped_state,pooled_state),proof


def contract(code,side):
    return dict(status=f'{STATUS}_FROZEN',source_role='U_s',native_smoke=True,code_commit=code,dataset=side,
                source_tx_reads=0,source_v_reads=0,target_reads=0,steps=STEPS,seed=SEED,
                parent_commit=PARENT_COMMIT,branch_commit=BRANCH_COMMIT,fit_packets=stage.cache.FIT_COUNT,
                ancestors=[x[1] for x in merge.SOURCES])


def prior_controls(project,side):
    parent = project/'runs'/prior.RUN
    branches = project/'runs'/protection.RUN
    for root,status in ((parent,prior.STATUS),(branches,protection.STATUS)):
        proof = read(root/'state.json')
        if proof['status'] != f'{status}_SCORED' or not proof['truth_last'] or proof['target_reads']:
            raise ValueError('Expected complete frozen source controls')
    primary = stage.matched.frozen(parent,side,PARENT_COMMIT,modes=prior.MODES,steps=0,cases=stage.VIEWS,count=stage.COUNT)
    secondary = protection.frozen(branches,side,BRANCH_COMMIT)
    matched = all(np.array_equal(a,b) for a,b in zip(primary[:3],secondary[:3],strict=True))
    for name in ('full','half_strength_merge'):
        matched = matched and np.array_equal(primary[3][:,prior.MODES.index(name)],
                                               secondary[3][:,protection.MODES.index(name)])
    if not matched:
        raise ValueError('Stage and alternate branch predictions must use the same native physical rows')
    index = protection.MODES.index('other')
    decisions = np.concatenate((primary[3],secondary[3][:,index:index+1]),axis=1)
    errors = np.concatenate((primary[4],secondary[4][:,index:index+1]),axis=1)
    return (*primary[:3],decisions,errors)


def worker(runtime,side):
    rt,project,root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for coherent stage merging')
    base.numerical_policy()
    torch.manual_seed(SEED)
    _,ids,_ = route.joint.window_screen.source_with_spawn_path(rt,side)
    fixed,teacher = route.load_model(project,side,'cuda'),route.joint.source_teacher(rt,side)
    anchor = stage.matched.stage.load_anchor(project,side)
    model,states,results = train(rt,project,side,ids,fixed,anchor,teacher)
    folder = root/side
    proof = dict(contract(rt['code_commit'],side),**results)
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof,weights=dict(zip(READOUTS,states,strict=True))),stream)
    base.write(folder/'fit.json',proof)
    controls = prior_controls(project,side)
    base.predict(rt,project,folder,side,model,teacher,controls,PARENT_MODES,READOUTS,
                 reference_run=prior.RUN,case_log='COHERENT_STAGE_SOURCE_CASE',max_rms_ratio=None)


def frozen(root,side,code):
    proof = read(root/side/'fit.json')
    if any(proof.get(k) != v for k,v in contract(code,side).items()):
        raise ValueError('Expected legal native stage merge proof')
    return stage.matched.frozen(root,side,code,modes=MODES,steps=STEPS,cases=stage.VIEWS,count=stage.COUNT)


def score(runtime):
    rt,project,root = spec(runtime)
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
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
