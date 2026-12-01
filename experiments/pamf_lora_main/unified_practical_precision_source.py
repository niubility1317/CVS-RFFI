"""Fit and freeze a shared residual-weighting stage on each native Practical source."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_channel_structure_source as matched
from experiments.pamf_lora_main import unified_hard_pair_curriculum as risk
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_residual_precision import PracticalResidualPrecision
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-residual-precision-source-s2026122041-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_precision_source'
SEED, STEPS = 2026122041, 640
GPUS, BATCH = matched.GPUS, matched.BATCH
VIEWS, COUNT = matched.VIEWS, matched.stage.COUNT
MODES = ('direct', 'full', 'uniform', 'weighted')
read, write = matched.read, matched.write
route, pre, cache = matched.route, matched.pre, matched.cache
STATUS = 'SOURCE_PRACTICAL_PRECISION'


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered Practical residual-precision run')
    return rt, project, root


def fit(rt, side, ids, model, teacher):
    started = time.monotonic()
    folder = Path(rt['run_root']) / side
    device = next(model.precision.parameters()).device
    fit_ids, _ = cache.previous.fit_and_used(np.asarray(ids))
    clean, observed, clean_logits, received_logits = cache.load_fit(rt, side, fit_ids, device)
    batch = BATCH[side]
    protect = clean[::5]
    with torch.no_grad():
        raw = observed[:batch]
        native = pair(raw) if side == 'wisig' else raw
        fixed = pre.branch_waveform(model.model, raw, model.anchor)
        full, uniform, weighted, valid = model.readouts(raw)
        if not bool(valid):
            raise FloatingPointError('Nonfinite real-checkpoint precision smoke')
        for waveform in (full, uniform, weighted):
            torch.testing.assert_close(waveform, fixed, rtol=0, atol=0)
        result = model(native)
        expected = pair(fixed) if side == 'wisig' else fixed
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        logits = teacher(torch.cat((clean[:batch], raw)))
        torch.testing.assert_close(logits, torch.cat((clean_logits[:batch], received_logits[:batch])),
                                   rtol=1.e-5, atol=1.e-5)
    print('PRACTICAL_PRECISION_NATIVE_SMOKE', side, 'PASS', flush=True)

    with torch.no_grad():
        base = torch.cat([pre.branch_waveform(model.model, x, model.anchor) for x in observed.split(batch)])
        base_logits = torch.cat([teacher(x) for x in base.split(batch)])
        base_clean = torch.cat([pre.branch_waveform(model.model, x, model.anchor) for x in protect.split(batch)])
    labels = clean_logits.argmax(1)
    confidence = clean_logits.softmax(1).amax(1)
    failed = base_logits.argmax(1) != labels
    sampler = risk.failure_sampler(np.asarray(failed.cpu().tolist(), dtype=bool))
    low = torch.arange(len(fit_ids), device=device) % len(VIEWS[1:]) == risk.LOW_URBAN_SLOT
    ready = time.monotonic()

    def loss(indices):
        controls = indices % len(protect)
        raw = torch.cat((observed[indices], protect[controls]))
        frame = model.prepare(raw)
        corrected, valid = model.restore(frame, model.shifts(frame))
        if not bool(valid):
            raise FloatingPointError('Invalid residual-weighted fit waveform')
        practical, clean_out = corrected.chunk(2)
        recognition = risk.recognition_loss(teacher(practical)[None], base_logits[indices][None], labels[indices],
                                            confidence[indices], low[indices][None])
        stable = pre.drift(practical, base[indices]) * ~failed[indices]
        preserve = pre.drift(clean_out, base_clean[controls]).mean()
        return recognition + .12 * stable.mean() / .08**2 + .35 * preserve / .04**2

    route.joint.optimizer.train_steps(model.precision, loss, device, size=len(fit_ids), batch=batch,
                                     steps=STEPS, seed=SEED, lr=.0003, label='practical-precision',
                                     dataset=side, sample_indices=sampler)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    trained = time.monotonic()
    with torch.no_grad():
        weights = torch.cat([model.shifts(model.prepare(x)) for x in observed[:64].split(batch)])
    proof = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'],
                 source_role='U_s', fit_packets=len(fit_ids), fit_cases=list(VIEWS[1:]), steps=STEPS,
                 low_urban_packets=int(low.sum()), teacher_mismatch_packets=int(failed.sum()),
                 source_tx_reads=0, source_v_reads=0, target_reads=0, reader_updated=False,
                 parameters=sum(p.numel() for p in model.precision.parameters()),
                 reference=route.CONTROLS[side], preparation_seconds=ready-started, fit_seconds=trained-ready,
                 shift_abs_mean=float(weights.abs().mean()),
                 shift_within_packet_sd_mean=float(weights.flatten(1).std(1).mean()))
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.precision.state_dict()), stream)
    write(folder/'fit.json', proof)


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for residual precision')
    numerical_policy()
    torch.manual_seed(SEED)
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, torch.device('cuda'))
    model = PracticalResidualPrecision(fixed, matched.stage.load_anchor(project, side)).cuda().eval()
    fit(rt, side, ids, model, teacher)

    def predict(native):
        return model.readouts(complex_iq(native) if side == 'wisig' else native)

    matched.predict_v(rt, project, side, model, (), teacher, modes=MODES, cases=VIEWS, count=COUNT,
                      native_prediction=predict)


def frozen(root, side, code):
    proof = read(root/side/'fit.json')
    if (proof['status'] != f'{STATUS}_WEIGHTS_FROZEN' or proof['fit_cases'] != list(VIEWS[1:])
            or proof['source_tx_reads'] != 0):
        raise ValueError('Missing the frozen Practical-only hidden-TX fit')
    return matched.frozen(root, side, code, modes=MODES, steps=STEPS, cases=VIEWS, count=COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Source truth requires both frozen predictions and the independent CPU scorer')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, predicted, errors) in complete.items():
        truth = matched.validation.source_truth(project, side, ids, rx)
        metrics = summarize(predicted, truth, rx, days, MODES, draws=2000, seed=matched.SEED)
        cases = matched.report_cases(predicted, truth, errors, modes=MODES, cases=VIEWS)
        for row in cases.values():
            row['weighted_paired'] = row.pop('structured_paired')
        write(root/side/'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
                                                   target_reads=0, practical=metrics, cases=cases))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root/'state.json', dict(status=f'{STATUS}_FROZEN', target_reads=0))
        with (root/'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        results = [read(root/side/'source-scores.json') for side in GPUS]
        if any(r['status'] != f'{STATUS}_SCORED' or not r['truth_last'] for r in results):
            raise ValueError('Incomplete Practical precision scoring')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    atomic(root/'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'score':score}[args.pop('action')](**args)
