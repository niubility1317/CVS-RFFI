"""Fit a native multiscale repair from same-packet source-clean demonstrations."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_repair_choice_source as previous
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_multiscale_repair import (
    MultiscaleRepair, RMS_LIMIT, WINDOWS, clean_proposals,
)
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_lora_main.unified_practical_stage_tuning import balanced_group_penalty
from experiments.pamf_lora_main.unified_teacher_gradient_probe import smooth_margin
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-multiscale-repair-source-s2026122241-r01'
MODULE = 'experiments.pamf_lora_main.unified_multiscale_repair_source'
STATUS = 'SOURCE_PRACTICAL_MULTISCALE_REPAIR'
PARENT_COMMIT = 'b38166c2405e300784a651ce7a8a8f7f0ccf2828'
SEED, STEPS, LR = 2026122241, 480, .0004
GPUS = {'lora': 5, 'wisig': 1}
READOUTS = ('multiscale_half', 'multiscale_full')
MODES = (*previous.MODES, *READOUTS)
lag, stage, route, read, write = previous.lag, previous.stage, previous.route, previous.read, previous.write
crossband = previous.crossband


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected an immutable multiscale source run')
    return rt, project, root


@torch.no_grad()
def demonstrations(model, frames, clean, guide, teacher, side):
    base, labels, confidence, _, _ = guide
    actual, targets, stats = [], [], []
    for view, values in enumerate(frames[:2]):
        reference = values.reference
        hard = (base[view].argmax(-1) != labels) & (confidence >= previous.TEACHER_CONFIDENCE)
        rows = torch.nonzero(hard, as_tuple=True)[0]
        correction = torch.zeros_like(reference)
        selected = torch.zeros_like(labels)
        for batch in rows.split(stage.BATCH[side]):
            if not len(batch):
                continue
            anchor = reference[batch]
            choices = clean_proposals(anchor, clean[batch], model.taper_64)
            proposals = teacher(torch.cat(tuple(choices.unbind(1))))
            if not bool(proposals.isfinite().all()):
                raise FloatingPointError('Nonfinite clean demonstration teacher scores')
            scores = proposals.unflatten(0, (choices.shape[1], len(batch))).transpose(0, 1)
            edits = choices - anchor[:, None]
            change = (rms(edits) / rms(anchor)[:, None]).squeeze(-1)
            target, _ = previous.teacher_choices(base[view, batch], scores, labels[batch], confidence[batch], change)
            choice = edits[torch.arange(len(batch), device=clean.device), (target - 1).clamp_min(0)]
            correction[batch] = torch.where(target[:, None] > 0, choice, 0.)
            selected[batch] = target
        actual.append(correction)
        targets.append(selected > 0)
        stats.append(dict(hard=int(hard.sum()), selected=torch.bincount(selected[hard], minlength=5).cpu().tolist()))
        print('MULTISCALE_REPAIR_DEMONSTRATIONS', side, view, stats[-1], flush=True)
    return torch.stack(actual), torch.stack(targets), stats


def learning_loss(scores, base, labels, confidence, low, edit, target, demonstrated, ref, clean_edit, clean_ref):
    target_labels = labels.expand_as(low).reshape(-1)
    margin = smooth_margin(scores.flatten(0, 1), target_labels).reshape_as(low)
    original = smooth_margin(base.flatten(0, 1), target_labels).reshape_as(low)
    hit = base.argmax(-1) == labels[None]
    trusted = confidence[None] >= previous.TEACHER_CONFIDENCE
    hard = ~hit & trusted
    weight = (.25 + .75 * confidence[None]) * (1. + .5 * low)
    repair_weight = weight * hard
    repairs = (F.softplus(.50 - margin) * repair_weight).sum() / repair_weight.sum().clamp_min(1.e-8)
    groups = F.one_hot(labels, scores.shape[-1]).to(margin.dtype)
    keep = balanced_group_penalty(F.relu(original - .05 - margin).square(), weight * hit * trusted, groups)
    scale = rms(ref)
    residual = ((edit - target) / scale).abs().square().mean(-1)
    teacher_rms_sq = (target / scale).abs().square().mean(-1)
    guided_weight = weight * demonstrated
    fit = (guided_weight * residual / teacher_rms_sq.clamp_min(.02**2)).sum() / guided_weight.sum().clamp_min(1.e-8)
    safe_drift = (((edit / scale).abs().square().mean(-1)) * ~hard).mean() / .10**2
    clean = (clean_edit / rms(clean_ref)).abs().square().mean() / .06**2
    return .80 * fit + .50 * repairs + keep + .06 * safe_drift + .20 * clean


def fit(rt, side, source, ids, spawn, fixed, anchor, teacher):
    folder = Path(rt['run_root']) / side
    frames, guide, timing = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    base, labels, confidence, jointly_wrong, low = guide
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    clean, _, _, _ = stage.cache.load_fit(rt, side, fit_ids, 'cuda')

    model = MultiscaleRepair().cuda()
    wrapper = PracticalDualExchange(fixed, anchor).cuda().eval()
    wrapper.fusion = model
    witness = tuple(wave[:stage.BATCH[side]] for wave in frames[0])
    native = witness[0] if side == 'lora' else pair(witness[0])
    expected = witness[1] if side == 'lora' else pair(witness[1])
    with torch.no_grad():
        torch.testing.assert_close(wrapper(native), expected, rtol=1.e-5, atol=1.e-6)
        for output in model.readouts(*witness):
            torch.testing.assert_close(output, witness[1], rtol=0, atol=0)
    print('MULTISCALE_REPAIR_SMOKE', side, 'PASS', flush=True)

    start = time.monotonic()
    target, demonstrated, evidence = demonstrations(model, frames, clean, guide, teacher, side)
    torch.cuda.synchronize()
    demonstration_seconds = time.monotonic() - start
    priority = (demonstrated.any(0) | jointly_wrong.any(0)).cpu().tolist()
    sampler = lag.parent.dual.risk.failure_sampler(np.asarray(priority, dtype=bool))

    def objective(rows):
        n = len(rows)
        clean_rows = rows % len(frames[2].reference)
        inputs = FusionInput(*(torch.cat((a[rows], b[rows], clean_values[clean_rows]))
                               for a, b, clean_values in zip(*frames, strict=True)))
        edit, clean_edit = model.correction(*inputs).split((2*n, n))
        ref = inputs.reference[:2*n]
        scores = teacher(ref + edit).unflatten(0, (2, n))
        return learning_loss(scores, base[:, rows], labels[rows], confidence[rows], low[:, rows],
            edit.unflatten(0, (2, n)), target[:, rows], demonstrated[:, rows],
            ref.unflatten(0, (2, n)), clean_edit, inputs.reference[2*n:])

    start = time.monotonic()
    route.joint.optimizer.train_steps(model, objective, labels.device, size=len(labels),
        batch=lag.parent.FIT_BATCH[side], steps=STEPS, seed=SEED, lr=LR, label='multiscale-repair',
        dataset=side, sample_indices=sampler)
    torch.cuda.synchronize()
    train_seconds = time.monotonic() - start
    model.eval().requires_grad_(False)
    with torch.no_grad():
        sample_edit = (rms(model.correction(*witness)) / rms(witness[1])).mean().item()
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'],
        source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=len(labels),
        steps=STEPS, seed=SEED, native_smoke=True, resolutions=list(WINDOWS), rms_limit=RMS_LIMIT,
        teacher_demonstrations=evidence, demonstration_seconds=demonstration_seconds,
        train_seconds=train_seconds, sample_mean_edit_rms=sample_edit,
        parameters=sum(p.numel() for p in model.parameters()), **timing)
    with (folder / 'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.state_dict()), stream)
    write(folder / 'fit.json', proof)
    return model


def fit_frozen(folder, side, code):
    proof = read(folder / 'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=stage.cache.FIT_COUNT,
        native_smoke=True, steps=STEPS, seed=SEED, resolutions=list(WINDOWS), rms_limit=RMS_LIMIT,
        real_cache_replay=True)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Source V replay requires a frozen multiscale candidate')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for multiscale synthesis')
    if not (project / 'runs' / lag.CACHE_RUN / side / 'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Registered source U context cache is required')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    teacher = route.joint.source_teacher(rt, side)
    anchor = stage.matched.stage.load_anchor(project, side)
    folder = root / side
    model = fit(rt, side, source, ids, spawn, fixed, anchor, teacher)
    fit_frozen(folder, side, rt['code_commit'])
    original = project / 'runs' / previous.RUN
    if read(original / 'state.json')['status'] != f'{previous.STATUS}_SCORED':
        raise ValueError('Expected complete archived source V controls')
    controls = previous.frozen(original, side, PARENT_COMMIT)
    crossband.predict_cached(rt, project, folder, side, model, teacher, controls, previous.MODES, READOUTS,
                             reference_run=previous.RUN, case_log='MULTISCALE_REPAIR_SOURCE_CASE')


def frozen(root, side, code):
    fit_frozen(root / side, side, code)
    return stage.matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Independent source scoring needs both complete blind matrices')
    complete = {side: frozen(root, side, rt['code_commit']) for side in GPUS}
    proposals = ('frame_additive', 'frequency_additive', 'crossband_additive')
    baseline = ('full', 'fixed_half_dose', *proposals, 'separate_three')
    for side, (ids, rx, days, pred, errors) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        hits = pred == truth
        strong, alternate = (hits[:, MODES.index(name)] for name in ('full', 'other'))
        prior_repair = hits[:, [MODES.index(name) for name in proposals]].any(1)
        comparisons, coverage, novel = {}, {}, {}
        for i, name in enumerate(READOUTS):
            row = (*baseline, *READOUTS[:i+1])
            column = MODES.index(name)
            score_row = summarize(pred[:, [MODES.index(control) for control in row]], truth, rx, days, row,
                                  draws=2000, seed=crossband.EVAL_SEED)
            comparisons[name] = dict(scores=score_row, passes=lag.parent.gain.replication.panel.parent.stage.qualifies(score_row))
            coverage[name] = lag.parent.gain.counts(strong, alternate, hits[:, column][:, None])
            novel[name] = (hits[:, column] & ~strong & ~prior_repair).sum(1).tolist()
        write(root / side / 'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
            target_reads=0, comparisons=comparisons, coverage=coverage, novel_repair_by_scene=novel,
            cases=stage.matched.report_cases(pred, truth, errors, modes=MODES, cases=stage.VIEWS)))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root / 'state.json', dict(status=f'{STATUS}_FROZEN', target_reads=0))
        with (root / 'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        scores = {side: read(root / side / 'source-scores.json') for side in GPUS}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Incomplete independent multiscale scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root / 'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {name: {side: s['comparisons'][name]['passes'] for side, s in scores.items()} for name in READOUTS}
    atomic(root / 'state.json', dict(status=f'{STATUS}_SCORED', target_reads=0, truth_last=True, passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    for operation in ('dispatch', 'worker', 'score'):
        command = commands.add_parser(operation)
        command.add_argument('runtime', type=Path)
        if operation == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    options = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[options.pop('operation')](**options)
