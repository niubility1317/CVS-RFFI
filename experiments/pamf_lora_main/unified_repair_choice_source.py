"""Teach an IQ-only restoration chooser from successful legal source-U edits."""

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
from experiments.pamf_lora_main import unified_separate_spectral_source as previous
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_crossband_spectral import CrossBandSpectralFusion
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_practical_dual_exchange import PracticalDualExchange
from experiments.pamf_lora_main.unified_repair_choice import CHOICES, FIXED_THRESHOLD, RepairChoiceFusion
from experiments.pamf_restoration.models import pair


RUN = '20261202-phase1-unified-practical-repair-choice-source-s2026122231-r02'
LORA_RUN = '20261202-phase1-unified-practical-repair-choice-source-s2026122231-r01'
LORA_COMMIT = '47185ebed77fa57865f65ec8060bbd76dc4e27f6'
MODULE = 'experiments.pamf_lora_main.unified_repair_choice_source'
STATUS = 'SOURCE_PRACTICAL_REPAIR_CHOICE'
PARENT_COMMIT = 'a5f82184d4b30c16dadf0bea7dfa29273f422b47'
CROSSBAND_COMMIT = previous.directions.PARENT_COMMIT
SEED, STEPS, LR, BATCH = 2026122231, 400, .001, 64
TEACHER_CONFIDENCE, TEACHER_GAP = .80, .02
THRESHOLDS = (FIXED_THRESHOLD, .60, .70, .80, .85, .90, .95, .98, 1.)
READOUTS = ('repair_choice_fixed', 'repair_choice_calibrated')
MODES = (*previous.MODES, *READOUTS)
GPUS = {'wisig': 1}
SIDES = ('lora', 'wisig')
lag, stage, route, read, write = previous.lag, previous.stage, previous.route, previous.read, previous.write
crossband = previous.directions.crossband


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered immutable repair chooser run')
    return rt, project, root


def teacher_choices(base, scores, labels, confidence, edit_rms):
    """Show the smallest actual repairing waveform, or the untouched anchor."""
    label = F.one_hot(labels, num_classes=scores.shape[-1]).bool()[:, None]
    wanted = scores.gather(2, labels[:, None, None].expand(-1, scores.shape[1], 1)).squeeze(2)
    gap = wanted - scores.masked_fill(label, -torch.inf).amax(-1)
    base_hit = base.argmax(-1) == labels
    hits = scores.argmax(-1) == labels[:, None]
    eligible = (hits & (gap >= TEACHER_GAP) & ~base_hit[:, None] &
                (confidence[:, None] >= TEACHER_CONFIDENCE))
    minimum = edit_rms.masked_fill(~eligible, torch.inf).argmin(1) + 1
    target = torch.where(eligible.any(1), minimum, 0)
    return target, torch.cat((base_hit[:, None], hits), dim=1)


@torch.no_grad()
def demonstrations(model, frames, guide, teacher, side):
    base, labels, confidence, _, _ = guide
    built = []
    for view, values in enumerate(frames):
        features, targets, all_hits = [], [], []
        size = stage.BATCH[side]
        for start in range(0, len(values.reference), size):
            at = slice(start, start + size)
            received, reference, alternate = (wave[at] for wave in values)
            options = model.options(received, reference, alternate)
            features.append(model.features(received, alternate, options))
            if view < 2:
                count = len(received)
                proposals = teacher(torch.cat(tuple(options[:, 1:].unbind(1))))
                if not bool(proposals.isfinite().all()):
                    raise FloatingPointError('Invalid frozen source teacher output')
                scores = proposals.unflatten(0, (len(CHOICES) - 1, count)).transpose(0, 1)
                moves = (rms(options[:, 1:] - reference[:, None]) / rms(reference)[:, None]).squeeze(-1)
                target, hits = teacher_choices(base[view, at], scores, labels[at], confidence[at], moves)
                targets.append(target)
                all_hits.append(hits)
        packed = torch.cat(features)
        if not bool(packed.isfinite().all()):
            raise FloatingPointError('Invalid source restoration choice features')
        built.append((packed, torch.cat(targets), torch.cat(all_hits)) if view < 2 else packed)
        print('REPAIR_CHOICE_SOURCE_DEMONSTRATIONS', side, view, len(packed), flush=True)
    first, second, clean = built
    features, targets, hits = (torch.stack((a, b)) for a, b in zip(first, second, strict=True))
    return features, targets, hits, clean


def calibrate(likelihood, suggested, hits, trusted, clean_likelihood):
    """Calibrate from withheld source-U physical packets with conservative ties."""
    chosen_hit = hits.gather(-1, suggested[..., None]).squeeze(-1)
    base = hits[..., 0]
    trials = []
    for threshold in THRESHOLDS:
        active = likelihood > threshold
        repair = int((active & trusted & ~base & chosen_hit).sum())
        harm = int((active & trusted & base & ~chosen_hit).sum())
        uncertain = int((active & ~trusted).sum())
        clean = int((clean_likelihood > threshold).sum())
        switches = int(active.sum())
        utility = repair - 2 * (harm + uncertain + clean)
        trials.append(dict(threshold=threshold, repairs=repair, harms=harm, uncertain=uncertain,
                           clean_switches=clean, practical_switches=switches, utility=utility))
    best = max(trials, key=lambda trial: (trial['utility'], -trial['practical_switches'] - trial['clean_switches'],
                                         trial['threshold']))
    return best, trials


def load_proposal(project, side):
    root = project / 'runs' / crossband.RUN
    if read(root / 'state.json')['status'] != f'{crossband.STATUS}_SCORED':
        raise ValueError('Expected the original frozen source-only crossband parent')
    crossband.fit_frozen(root / side, side, CROSSBAND_COMMIT)
    payload = torch.load(root / side / 'head.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != read(root / side / 'fit.json'):
        raise ValueError('Source proposal checkpoint and prior fit proof differ')
    model = CrossBandSpectralFusion()
    model.load_state_dict(payload['weights'], strict=True)
    return model


def fit(rt, project, side, source, ids, spawn, fixed, anchor, teacher):
    folder = Path(rt['run_root']) / side
    frames, guide, timing = lag.prepare(rt, side, source, ids, spawn, fixed, anchor, teacher, folder)
    _, labels, confidence, _, low = guide
    model = RepairChoiceFusion(load_proposal(project, side)).cuda()
    wrapped = PracticalDualExchange(fixed, anchor).cuda().eval()
    wrapped.fusion = model
    sample = tuple(wave[:stage.BATCH[side]] for wave in frames[0])
    native = sample[0] if side == 'lora' else pair(sample[0])
    expected = sample[1] if side == 'lora' else pair(sample[1])
    with torch.no_grad():
        torch.testing.assert_close(wrapped(native), expected, rtol=1.e-5, atol=1.e-6)
        options = model.options(*sample)
        for i, wave in enumerate((*model.proposal.directional_readouts(*sample), model.proposal(*sample)), 1):
            torch.testing.assert_close(options[:, i], wave, rtol=0, atol=0)
    print('REPAIR_CHOICE_SMOKE', side, 'PASS', flush=True)

    start = time.monotonic()
    features, targets, hits, clean = demonstrations(model, frames, guide, teacher, side)
    torch.cuda.synchronize()
    demonstration_seconds = time.monotonic() - start
    order = np.random.default_rng(SEED).permutation(len(labels))
    cut = len(order) // 5
    device = labels.device
    heldout, training = (torch.tensor(part.tolist(), dtype=torch.long, device=device)
                         for part in (order[:cut], order[cut:]))
    clean_indices = torch.arange(0, len(labels), 5, device=device)
    if len(clean_indices) != len(clean):
        raise ValueError('Clean source context does not match the fixed fifth-packet subsample')
    clean_hold = torch.isin(clean_indices, heldout)
    clean_train = clean[~clean_hold]
    sample_repairs = (targets[:, training] != 0).any(0)
    sampler = lag.parent.dual.risk.failure_sampler(np.asarray(sample_repairs.cpu().tolist(), dtype=bool))

    def objective(rows):
        ids = training[rows]
        n = len(ids)
        practical = features[:, ids].flatten(0, 1)
        clean_batch = clean_train[rows % len(clean_train)]
        logits = model.policy(torch.cat((practical, clean_batch)))
        target = targets[:, ids].flatten()
        positive = target != 0
        binary = torch.cat((positive, torch.zeros(n, dtype=torch.bool, device=device)))
        weights = torch.cat((1. + .5 * low[:, ids].flatten(), torch.ones(n, device=device)))
        detect = F.binary_cross_entropy_with_logits(logits[:, 0], binary.float(), weight=weights)
        rank = F.cross_entropy(logits[:2*n, 1:], (target - 1).clamp_min(0), reduction='none')
        repair_weight = weights[:2*n] * positive
        return detect + (repair_weight * rank).sum() / repair_weight.sum().clamp_min(1.)

    start = time.monotonic()
    route.joint.optimizer.train_steps(model.policy, objective, device, size=len(training), batch=BATCH,
        steps=STEPS, seed=SEED, lr=LR, label='repair-choice', dataset=side, sample_indices=sampler)
    torch.cuda.synchronize()
    train_seconds = time.monotonic() - start
    model.eval().requires_grad_(False)
    with torch.no_grad():
        probability, suggested = (x.unflatten(0, (2, len(heldout))) for x in
                                  model.decision(features[:, heldout].flatten(0, 1)))
        clean_probability, _ = model.decision(clean[clean_hold])
        best, calibration = calibrate(probability, suggested, hits[:, heldout],
                                      confidence[heldout] >= TEACHER_CONFIDENCE, clean_probability)
        model.threshold.fill_(best['threshold'])
        trained_repairs = torch.bincount(targets[:, training].flatten(), minlength=len(CHOICES)).cpu().tolist()
        held_repairs = torch.bincount(targets[:, heldout].flatten(), minlength=len(CHOICES)).cpu().tolist()
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'],
        source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=len(labels),
        training_packets=len(training), calibration_packets=len(heldout), steps=STEPS, seed=SEED,
        proposal_commit=CROSSBAND_COMMIT, native_smoke=True, selected_threshold=best['threshold'],
        demonstration_seconds=demonstration_seconds, train_seconds=train_seconds,
        teacher_choice_names=list(CHOICES), teacher_choices_train=trained_repairs,
        teacher_choices_calibration=held_repairs, clean_calibration_packets=int(clean_hold.sum()),
        calibration=calibration, trainable_parameters=sum(p.numel() for p in model.policy.parameters()), **timing)
    with (folder / 'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.state_dict()), stream)
    write(folder / 'fit.json', proof)
    return model


class PredictionChoices:
    """Retain blind per-scene action counts independently of classifier truth."""

    def __init__(self, model):
        self.model = model
        self.routes = []

    def readouts(self, received, reference, alternate):
        options, routes = self.model.choices(received, reference, alternate)
        self.routes.append(torch.stack(routes).cpu())
        index = torch.arange(len(options), device=options.device)
        return tuple(options[index, selected] for selected in routes)

    def counts(self, count):
        routes = torch.cat(self.routes, dim=1).unflatten(1, (len(stage.VIEWS), count))
        return {name: {scene: torch.bincount(routes[i, j], minlength=len(CHOICES)).tolist()
                       for j, scene in enumerate(stage.VIEWS)} for i, name in enumerate(READOUTS)}


def fit_frozen(folder, side, code):
    proof = read(folder / 'fit.json')
    expected = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=code, source_role='U_s',
        source_tx_reads=0, source_v_reads=0, target_reads=0, fit_packets=stage.cache.FIT_COUNT,
        steps=STEPS, seed=SEED, proposal_commit=CROSSBAND_COMMIT, native_smoke=True, real_cache_replay=True)
    if (any(proof.get(k) != value for k, value in expected.items()) or proof.get('selected_threshold') not in THRESHOLDS):
        raise ValueError('Source V replay requires frozen and source-calibrated selection weights')


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected source repair chooser GPU')
    if not (project / 'runs' / lag.CACHE_RUN / side / 'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Registered source U contexts are required')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    teacher = route.joint.source_teacher(rt, side)
    anchor = stage.matched.stage.load_anchor(project, side)
    folder = root / side
    fitted = fit(rt, project, side, source, ids, spawn, fixed, anchor, teacher)
    fit_frozen(folder, side, rt['code_commit'])
    parent = project / 'runs' / previous.RUN
    if read(parent / 'state.json')['status'] != f'{previous.STATUS}_SCORED':
        raise ValueError('Expected the complete archived source V controls')
    archived = previous.frozen(parent, side, PARENT_COMMIT)
    prediction = PredictionChoices(fitted)
    crossband.predict_cached(rt, project, folder, side, prediction, teacher, archived, previous.MODES, READOUTS,
                             reference_run=previous.RUN, case_log='REPAIR_CHOICE_SOURCE_CASE')
    write(folder / 'routes.json', prediction.counts(len(archived[0])))


def prediction_root(root, side, code):
    return (root.parent / LORA_RUN, LORA_COMMIT) if side == 'lora' else (root, code)


def frozen(root, side, code):
    origin, origin_code = prediction_root(root, side, code)
    fit_frozen(origin / side, side, origin_code)
    return stage.matched.frozen(origin, side, origin_code, modes=MODES, steps=STEPS,
                                cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Independent source truth needs both blind prediction matrices')
    complete = {side: frozen(root, side, rt['code_commit']) for side in SIDES}
    baseline = ('full', 'fixed_half_dose', 'crossband_additive', 'frame_additive', 'frequency_additive', 'separate_three')
    for side, (ids, rx, days, pred, errors) in complete.items():
        truth = lag.parent.gain.validation.source_truth(project, side, ids, rx)
        hits = pred == truth
        strong, alternate = (hits[:, MODES.index(name)] for name in ('full', 'other'))
        comparisons, coverage = {}, {}
        for i, name in enumerate(READOUTS):
            row = (*baseline, *READOUTS[:i+1])
            result = summarize(pred[:, [MODES.index(control) for control in row]], truth, rx, days, row,
                               draws=2000, seed=crossband.EVAL_SEED)
            comparisons[name] = dict(scores=result, passes=lag.parent.gain.replication.panel.parent.stage.qualifies(result))
            coverage[name] = lag.parent.gain.counts(strong, alternate, hits[:, MODES.index(name)][:, None])
        origin, _ = prediction_root(root, side, rt['code_commit'])
        routing = read(origin / side / 'routes.json')
        write(root / side / 'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
            target_reads=0, comparisons=comparisons, coverage=coverage, route_counts=routing,
            cases=stage.matched.report_cases(pred, truth, errors, modes=MODES, cases=stage.VIEWS)))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    source = root.parent / LORA_RUN
    prior = read(source / 'state.json')
    if prior['status'] != 'FAILED' or prior['exit_codes'].get('lora') != 0:
        raise ValueError('The original LoRa worker must finish successfully before its independent replay is reused')
    fit_frozen(source / 'lora', 'lora', LORA_COMMIT)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in SIDES:
            frozen(root, side, rt['code_commit'])
        write(root / 'lora-reuse.json', dict(run_id=LORA_RUN, code_commit=LORA_COMMIT,
              source_role='V', trained_again=False, predicted_again=False, target_reads=0))
        atomic(root / 'state.json', dict(status=f'{STATUS}_FROZEN', target_reads=0))
        with (root / 'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        scores = {side: read(root / side / 'source-scores.json') for side in SIDES}
        if any(s['status'] != f'{STATUS}_SCORED' or not s['truth_last'] for s in scores.values()):
            raise ValueError('Incomplete independent repair chooser scoring')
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
