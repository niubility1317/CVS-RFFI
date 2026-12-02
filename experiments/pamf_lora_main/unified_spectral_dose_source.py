"""Learn common grouped repair/protection of frozen spectral correction doses."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_overlap_spectral_source as parent
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_overlap_spectral import OverlapSpectralFusion
from experiments.pamf_lora_main.unified_practical_dual_exchange import PracticalDualExchange
from experiments.pamf_lora_main.unified_practical_stage_tuning import LowUrbanGuard, repair_and_group_keep
from experiments.pamf_lora_main.unified_spectral_dose import AdaptiveSpectrumDose, DoseContext
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-spectral-dose-source-s2026122191-r01'
MODULE = 'experiments.pamf_lora_main.unified_spectral_dose_source'
STATUS = 'SOURCE_PRACTICAL_SPECTRAL_DOSE'
PARENT_COMMIT = 'b114b5ef4949538e3c1908c455759df0a6c9c724'
GPUS = parent.GPUS
SEED, STEPS, LR = 2026122191, 360, .0008
READOUTS = ('fixed_half_dose', 'adaptive_dose')
MODES = (*parent.MODES, *READOUTS)
lag, stage, route, read, write = parent.lag, parent.stage, parent.route, parent.read, parent.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the registered immutable spectral dose run')
    return rt, project, root


def load_spectrum(project, side):
    folder = project/'runs'/parent.RUN/side
    parent.fit_frozen(folder, PARENT_COMMIT, side)
    proof = read(folder/'fit.json')
    payload = torch.load(folder/'head.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != proof:
        raise ValueError('Frozen spectrum head differs from its lawful fit proof')
    spectrum = OverlapSpectralFusion()
    spectrum.load_state_dict(payload['weights'], strict=True)
    return spectrum.cuda().eval().requires_grad_(False)


@torch.no_grad()
def prepare(model, frames, side):
    contexts = []
    for frame in frames:
        parts = [model.context(*x) for x in zip(*(v.split(stage.BATCH[side]) for v in frame), strict=True)]
        contexts.append(DoseContext(*(torch.cat(v) for v in zip(*parts, strict=True))))
    return tuple(contexts)


def fit(rt, project, root, side, ids, fixed, anchor, teacher):
    started = time.monotonic()
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    raw, observed, clean_logits, observed_logits = stage.cache.load_fit(rt, side, fit_ids, 'cuda')
    prototype = PracticalDualExchange(fixed, anchor).cuda().eval()
    lag.parent.native_smoke(side, fixed, anchor, prototype, teacher, raw, observed, clean_logits, observed_logits)
    u_cache = project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt'
    frames, guide, cache_seconds = lag.load_cache(u_cache, lag.cache_contract(side, fit_ids, rt['frozen_sources']), 'cuda')
    torch.testing.assert_close(frames[0].received[:1], observed[:1], rtol=0, atol=0)
    reference, labels, confidence, joint_wrong, low = guide
    model = AdaptiveSpectrumDose(load_spectrum(project, side)).cuda().eval()
    upper = stage.BATCH[side]
    first = tuple(v[:upper] for v in frames[0])
    with torch.no_grad():
        fx = model.context(*first)
        unit = torch.ones((upper,2),device=fx.reference.device)
        torch.testing.assert_close(model.apply_dose(fx, unit), model.spectrum(*first), rtol=1.e-5, atol=1.e-6)
        expected, updated = model.readouts(*first)
        torch.testing.assert_close(updated, expected, rtol=0, atol=0)
        prototype.fusion = model
        native = first[0] if side == 'lora' else pair(first[0])
        output = prototype(native)
        torch.testing.assert_close(output, updated if side == 'lora' else pair(updated), rtol=1.e-5, atol=1.e-6)
    print('PRACTICAL_SPECTRAL_DOSE_SMOKE', side, 'PASS', flush=True)

    guard = LowUrbanGuard(frames[0].received,frames[1].received,torch.stack((frames[0].reference,frames[1].reference)),
                          reference,labels,confidence,low,seed=SEED+1)
    ctx = prepare(model, frames, side)
    del frames, raw, observed, clean_logits, observed_logits
    prepared = time.monotonic() - started
    sampler = lag.parent.dual.risk.failure_sampler(np.asarray(joint_wrong.any(0).cpu().tolist(),dtype=bool))

    def objective(rows):
        n = len(rows)
        clean_rows = rows % len(ctx[2].reference)
        guard_rows = guard.draw_indices()
        from_first = low[0,guard_rows,None]
        guard_input = DoseContext(*(torch.where(from_first,a[guard_rows],b[guard_rows]) for a,b in zip(ctx[0],ctx[1],strict=True)))
        selected = (rows,rows,clean_rows)
        joined = DoseContext(*(torch.cat([x[i] for x,i in zip(fields,selected,strict=True)]+[last])
                               for fields,last in zip(zip(*ctx,strict=True),guard_input,strict=True)))
        dose = model.gate(joined.features).sigmoid()
        restored, clean, protected = model.apply_dose(joined,dose).split((2*n,n,len(guard_rows)))
        readouts = teacher(torch.cat((restored,protected)))
        scores = readouts[:2*n].unflatten(0,(2,n))
        repair, keep = repair_and_group_keep(scores,reference[:,rows],labels[rows],confidence[rows],low[:,rows],
                          restored.unflatten(0,(2,n)),joined.reference[:2*n].unflatten(0,(2,n)),
                          clean,ctx[2].reference[clean_rows])
        preserve = guard.loss(protected,readouts[2*n:],guard_input.reference,labels[guard_rows],guard.margin[guard_rows])
        return repair + keep + .50 * preserve

    start = time.monotonic()
    route.joint.optimizer.train_steps(model.gate,objective,labels.device,size=len(labels),batch=lag.parent.FIT_BATCH[side],
          steps=STEPS,seed=SEED,lr=LR,label='spectral-dose',dataset=side,sample_indices=sampler)
    torch.cuda.synchronize()
    training = time.monotonic()-start
    with torch.no_grad():
        doses = model.gate(torch.cat((ctx[0].features,ctx[1].features))).sigmoid()
        quantiles = torch.quantile(doses,doses.new_tensor((.05,.50,.95)),dim=0).cpu().tolist()
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN',dataset=side,code_commit=rt['code_commit'],steps=STEPS,seed=SEED,
                 source_role='U_s',source_tx_reads=0,source_v_reads=0,target_reads=0,fit_packets=len(labels),
                 parameters=sum(x.numel() for x in model.gate.parameters()),parent_commit=PARENT_COMMIT,
                 guard_groups=len(guard.pools),cache_load_seconds=cache_seconds,prepare_seconds=prepared,
                 train_seconds=training,source_dose_quantiles=quantiles)
    with (root/side/'gate.pt').open('xb') as stream:
        torch.save(dict(proof=proof,weights=model.gate.state_dict()),stream)
    write(root/side/'fit.json',proof)
    return model.eval().requires_grad_(False)


def fit_frozen(folder, side, code):
    proof = read(folder/'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN',dataset=side,code_commit=code,steps=STEPS,seed=SEED,
                    source_role='U_s',source_tx_reads=0,source_v_reads=0,target_reads=0,
                    fit_packets=stage.cache.FIT_COUNT,parent_commit=PARENT_COMMIT)
    if any(proof.get(k)!=v for k,v in expected.items()):
        raise ValueError('Expected both correction scales to be frozen before source V')
    return proof


@torch.no_grad()
def predict(rt, project, root, side, model, teacher):
    folder = root/side
    fit_frozen(folder,side,rt['code_commit'])
    prior = project/'runs'/parent.RUN
    ids,rx,days,controls,errors = parent.frozen(prior,side,PARENT_COMMIT)
    context = prior/side/'source-v-branches'
    contract = parent.v_contract(rt,side,ids)
    index = read(context/'index.json')
    if (index['status']!='V_BRANCHES_FROZEN' or index['contract']!=contract or index['cases']!=list(stage.VIEWS)
            or index['replayed_decisions']!=2*len(ids)*len(stage.VIEWS)):
        raise ValueError('Expected the fully verified source V prediction-only cache')
    decision, distortion = [], []
    begun, loading = time.monotonic(), 0.
    for i,scene in enumerate(stage.VIEWS):
        t0 = time.monotonic()
        frame = parent.load_scene(context/f'{scene}.pt',contract,scene,'cuda')
        torch.cuda.synchronize()
        loading += time.monotonic()-t0
        if scene=='clean':
            clean = frame.received
        new, errs, witness = parent.decide(side,frame,model,teacher,clean)
        if not np.array_equal(witness,controls[i,MODES.index('full'),:len(witness)]):
            raise ValueError('Cached full branch readout disagrees with the frozen original')
        decision.append(new)
        distortion.append(errs)
        print('SPECTRAL_DOSE_SOURCE_CASE',side,scene,len(ids),flush=True)
    with (folder/'source-predictions.npz').open('xb') as stream:
        np.savez(stream,ids=ids,rx=rx,days=days,predictions=np.concatenate((controls,np.stack(decision)),1),
                 waveform=np.concatenate((errors,np.stack(distortion)),1))
    write(folder/'predictions-frozen.json',dict(status='SOURCE_CHANNEL_STRUCTURE_PREDICTIONS_FROZEN',
        dataset=side,count=len(ids),source_role='V',cases=list(stage.VIEWS),modes=list(MODES),
        code_commit=rt['code_commit'],source_truth_reads=0,target_reads=0,reused=list(parent.MODES),
        reference_run=parent.RUN,source_prediction_seconds=time.monotonic()-begun,load_seconds=loading))


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(GPUS[side]):
        raise ValueError('Expected registered spectral dose GPU')
    numerical_policy()
    torch.manual_seed(SEED)
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt,side)
    teacher = route.joint.source_teacher(rt,side)
    fixed = route.load_model(project,side,'cuda')
    anchor = stage.matched.stage.load_anchor(project,side)
    model = fit(rt,project,root,side,ids,fixed,anchor,teacher)
    predict(rt,project,root,side,model,teacher)


def frozen(root, side, code):
    fit_frozen(root/side,side,code)
    return stage.matched.frozen(root,side,code,modes=MODES,steps=STEPS,cases=stage.VIEWS,count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or read(root/'state.json')['status']!=f'{STATUS}_FROZEN':
        raise ValueError('Only open source truth after both complete prediction matrices freeze')
    complete = {side:frozen(root,side,rt['code_commit']) for side in GPUS}
    for side,(ids,rx,days,preds,distortion) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project,side,ids,rx)
        comparisons, coverage = {}, {}
        hits = preds==truth
        original, alternate = (hits[:,MODES.index(x)] for x in ('full','other'))
        base = ('full','half_strength_merge','in_phase','overlap_complex')
        for name in READOUTS:
            names = (*base,'fixed_half_dose',name) if name=='adaptive_dose' else (*base,name)
            cols = [MODES.index(x) for x in names]
            result = summarize(preds[:,cols],truth,rx,days,names,draws=2000,seed=SEED)
            comparisons[name] = dict(scores=result,passes=lag.parent.gain.replication.panel.parent.stage.qualifies(result))
            coverage[name] = lag.parent.gain.counts(original,alternate,hits[:,MODES.index(name)][:,None])
        write(root/side/'source-scores.json',dict(status=f'{STATUS}_SCORED',dataset=side,truth_last=True,target_reads=0,
            comparisons=comparisons,coverage=coverage,
            cases=stage.matched.report_cases(preds,truth,distortion,modes=MODES,cases=stage.VIEWS)))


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
        if any(r['status']!=f'{STATUS}_SCORED' or not r['truth_last'] for r in scores.values()):
            raise ValueError('Missing independent source spectral-dose scoring')
    except (OSError,ValueError,subprocess.SubprocessError):
        atomic(root/'state.json',dict(status=f'{STATUS}_SCORING_FAILED',target_reads=0))
        raise
    passes = {name:{side:s['comparisons'][name]['passes'] for side,s in scores.items()} for name in READOUTS}
    atomic(root/'state.json',dict(status=f'{STATUS}_SCORED',truth_last=True,target_reads=0,passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation',required=True)
    for name in ('dispatch','worker','score'):
        command = commands.add_parser(name)
        command.add_argument('runtime',type=Path)
        if name=='worker':
            command.add_argument('side',choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('operation')](**args)
