"""Compare matched-RMS IQ directions with the same strong and independent branches."""

import argparse
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments.pamf_lora_main import unified_practical_complement_router_source as router
from experiments.pamf_lora_main.unified_practical_moment_constraint import (
    MAX_EDIT, READOUTS, NativeMomentConstrainedFusion, moments,
)
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_stage_precision_source import validate_cached
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261203-phase1-unified-practical-moment-constraint-source-s2026123103-r02'
MODULE = 'experiments.pamf_lora_main.unified_practical_moment_constraint_source'
STATUS = 'SOURCE_PRACTICAL_MOMENT_CONSTRAINT'
ROUTER_COMMIT = '0d766931a39b97986becc6106867960f858ee5bf'
GPUS = {'lora': 3, 'wisig': 7}
REMOVAL_CUTS = (.01, .05)
REUSED = router.MODES
MODES = (*REUSED, *READOUTS)
base, stage, lag, route, read, write = router.base, router.stage, router.lag, router.route, router.read, router.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the registered moment-constraint launch')
    return rt, project, root


def moment_distance(delta):
    return torch.stack((delta[..., :2].square().sum(-1).sqrt(), delta[..., 2].abs()), dim=-1)


def invariant_moments(values):
    return torch.stack((values[..., :2].square().sum(-1).sqrt(), values[..., 2]), dim=-1)


def case(model, packed):
    ref = packed[1]
    waves, removed = model.proposals(packed[0], ref)
    normalized = (waves - ref[:, None]) / rms(ref)[:, None]
    doses = normalized.abs().square().mean(-1).sqrt()
    drift = moment_distance(moments(waves) - moments(ref)[:, None])
    valid = waves.isfinite().all() & drift.isfinite().all() & removed.isfinite().all()
    return waves, doses, drift, removed, valid


def quantiles(values):
    return torch.quantile(values, values.new_tensor([.50, .95, 1.]), dim=0).tolist()


def verify_dose(values):
    mismatch = (values.amax(-1) - values.amin(-1)).amax().item()
    if mismatch > 2.e-6 or values.amax().item() > MAX_EDIT + 2.e-6:
        raise ValueError('Native alternatives exceed the common matched dose')
    return mismatch


@torch.no_grad()
def source_panel(rt, project, side, ids, model, teacher, used, graph):
    source_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    clean, original_raw, _, _ = stage.cache.load_fit(rt, side, source_ids, 'cuda')
    contract = lag.cache_contract(side, source_ids, rt['frozen_sources'])
    contexts = project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt'
    frames, guidance, load_seconds = lag.load_cache(contexts, contract, 'cuda')
    packed = torch.stack([x[:stage.BATCH[side]] for x in frames[0]])
    torch.testing.assert_close(packed[0], original_raw[:len(packed[0])], rtol=0, atol=0)
    native = packed[0] if side=='lora' else pair(packed[0])
    restored = model(native)
    eager, replay = case(model, packed), graph(packed)
    if not bool(eager[-1] & replay[-1]) or restored.shape != native.shape or restored.dtype != native.dtype:
        raise ValueError('The moment constraint changed the native layout or produced nonfinite output')
    torch.testing.assert_close(restored if side=='lora' else complex_iq(restored), eager[0][:, -1], rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(teacher(packed[1]), guidance[0][0][:len(packed[1])], rtol=1.e-5, atol=1.e-5)
    for x,y in zip(eager[:-1], replay[:-1], strict=True):
        torch.testing.assert_close(x,y,rtol=1.e-5,atol=1.e-6)
    verify_dose(replay[1])
    print('MOMENT_CONSTRAINT_SOURCE_SMOKE', side, 'PASS', flush=True)

    with np.load(project/'runs'/router.RUN/side/'gate-source-roles.npz', allow_pickle=False) as index:
        held = index['ids'][index['roles'] == 2]
    positions = np.flatnonzero(np.isin(source_ids, held))
    if len(positions) != len(held) or np.any(np.isin(held, used)):
        raise ValueError('Expected the held source packets disjoint from the independent model')
    source = route.joint.optimizer.tensor(positions, clean.device)
    u_audit = {}
    for i,(key,frame) in enumerate(zip(('practical_first','practical_partner','clean'),frames,strict=True)):
        clean_rows = source if i < 2 else source[source % 5 == 0]
        native_rows = clean_rows if i < 2 else clean_rows // 5
        deviations, edits, ratios, errors = [], [], [], []
        for r,t in zip(native_rows.split(stage.BATCH[side]),clean_rows.split(stage.BATCH[side]),strict=True):
            packed = torch.stack([x[r] for x in frame])
            waves, dose, drift, fraction, valid = graph(packed)
            if not bool(valid):
                raise FloatingPointError('Nonfinite frozen source moment diagnostic')
            identity = invariant_moments(moments(clean[t]))
            outcomes = torch.cat((packed[1][:,None],waves),dim=1)
            errors.append((invariant_moments(moments(outcomes)) - identity[:,None]).abs())
            deviations.append(drift)
            edits.append(dose)
            ratios.append(fraction)
        sizes = torch.cat(edits)
        u_audit[key] = dict(count=len(native_rows), edit_rms=quantiles(sizes), matched_error=verify_dose(sizes),
            anchor_drift=quantiles(torch.cat(deviations)), removed_fraction=quantiles(torch.cat(ratios)),
            clean_invariant_error=quantiles(torch.cat(errors)))
    return dict(held_packets=len(source), cache_load_seconds=load_seconds, views=u_audit)


def proof(side, code):
    return dict(status=f'{STATUS}_STRUCTURE_FROZEN',dataset=side,code_commit=code,steps=0,
        source_role='U_s',source_tx_reads=0,source_v_reads=0,target_reads=0,native_smoke=True,
        independent_run=router.independent.RUN,independent_commit=router.PARENT_COMMIT,
        router_run=router.RUN,router_commit=ROUTER_COMMIT,rms_limit=MAX_EDIT)


@torch.no_grad()
def worker(runtime, side):
    rt,project,root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected moment-constraint GPU')
    base.numerical_policy()
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    anchor = stage.matched.stage.load_anchor(project, side)
    alternative, used = router.load_independent(project, side)
    model = NativeMomentConstrainedFusion(fixed, alternative, anchor).cuda().eval().requires_grad_(False)
    folder = root/side
    graph = GraphCache(lambda packed:case(model,packed), validator=validate_cached)
    started = time.monotonic()
    audit = source_panel(rt,project,side,ids,model,teacher,used,graph)
    write(folder/'source-u-audit.json',audit)
    write(folder/'fit.json',dict(proof(side,rt['code_commit']),source_diagnostic_seconds=time.monotonic()-started))
    print('MOMENT_CONSTRAINT_STRUCTURE_FROZEN', side, flush=True)

    controls = router.frozen(project/'runs'/router.RUN, side, ROUTER_COMMIT)
    edits, drifts, removal = [], [], []

    def readouts(raw, strong, other):
        waves, dose, drift, fraction, valid = graph(torch.stack((raw,strong,other)))
        if not bool(valid):
            raise FloatingPointError('Nonfinite cached source V candidate')
        edits.append(dose)
        drifts.append(drift)
        removal.append(fraction)
        return waves.unbind(1)

    base.predict_cached(rt,project,folder,side,SimpleNamespace(readouts=readouts),teacher,controls,REUSED,READOUTS,
                        reference_run=router.RUN,case_log='MOMENT_CONSTRAINT_CASE')
    shape = (len(stage.VIEWS),len(controls[0]))
    doses = torch.cat(edits).reshape(*shape,len(READOUTS))
    drift = torch.cat(drifts).reshape(*shape,len(READOUTS),2)
    removed = torch.cat(removal).reshape(*shape)
    mismatch = verify_dose(doses)
    with (folder/'source-v-moment-panels.npz').open('xb') as stream:
        to_numpy = lambda x:np.asarray(x.cpu().tolist(),dtype=np.float32)
        np.savez(stream,ids=controls[0],removed=to_numpy(removed),doses=to_numpy(doses),drift=to_numpy(drift))
    write(folder/'dose.json', dict(max_mismatch=mismatch,quantile_order=['p50','p95','max'],
        views={scene:dict(dose=quantiles(d),moment_drift=quantiles(k),removed=quantiles(r))
               for scene,d,k,r in zip(stage.VIEWS,doses,drift,removed,strict=True)}))


def frozen(root, side, code):
    folder = root/side
    record = read(folder/'fit.json')
    if any(record.get(k) != v for k,v in proof(side,code).items()) or not (folder/'dose.json').is_file():
        raise ValueError('Expected the frozen zero-update moment-constrained structure')
    return stage.matched.frozen(root,side,code,modes=MODES,steps=0,cases=stage.VIEWS,count=stage.COUNT)


def stratified_panel(folder, ids, rx, predictions, truth):
    with np.load(folder/'source-v-moment-panels.npz',allow_pickle=False) as panel:
        fractions = panel['removed']
        if not np.array_equal(ids,panel['ids']) or fractions.shape != (len(stage.VIEWS),len(ids)):
            raise ValueError('Moment diagnostic and prediction IDs do not align')
    groups = np.digitize(fractions, REMOVAL_CUTS)
    hits = predictions == truth[None,None,:]
    final = hits[:,MODES.index('moment_preserving')]
    comparisons = ('full','equal_dose_original','equal_dose_gain_phase')
    reports = {}
    for key,indices in (('six_scene',slice(1,None)),('low_urban',slice(-1,None))):
        reports[key] = {}
        for group in range(1+len(REMOVAL_CUTS)):
            keep = groups[indices] == group
            scores = {}
            for name in comparisons:
                before = hits[indices,MODES.index(name)]
                after = final[indices]
                repairs = int((after & ~before & keep).sum())
                harms = int((before & ~after & keep).sum())
                scores[name] = dict(repairs=repairs,harms=harms,net=repairs-harms)
            reports[key][str(group)] = dict(count=int(keep.sum()),comparisons=scores)
    return dict(removed_energy_cutoffs=list(REMOVAL_CUTS),truth_last=True,bins=reports)


def score(runtime):
    rt,project,root = spec(runtime)
    base.write_scores(rt,project,root,STATUS,frozen,MODES,READOUTS,REUSED,diagnostics=stratified_panel)


def dispatch(runtime):
    base.dispatch_run(runtime,spec,RUN,MODULE,STATUS,frozen,READOUTS[2:],gpus=GPUS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action',required=True)
    for name in ('dispatch','worker','score'):
        command = actions.add_parser(name)
        command.add_argument('runtime',type=Path)
        if name=='worker':
            command.add_argument('side',choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)


if __name__=='__main__':
    main()
