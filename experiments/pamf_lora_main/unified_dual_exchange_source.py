"""Compare one complete LoRa/WiSig fusion structure under the same Practical protocol."""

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
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_dual_exchange import FusionInput, PracticalDualExchange
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-dual-exchange-source-s2026122051-r01'
MODULE = 'experiments.pamf_lora_main.unified_dual_exchange_source'
SEED, STEPS = 2026122051, 960
GPUS, BATCH = matched.GPUS, matched.BATCH
VIEWS, COUNT = matched.VIEWS, matched.stage.COUNT
MODES = ('direct', 'full', 'without_alternate', 'fused')
read, write = matched.read, matched.write
route, pre, cache = matched.route, matched.pre, matched.cache
STATUS = 'SOURCE_PRACTICAL_DUAL_EXCHANGE'


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered Practical dual-branch exchange experiment')
    return rt, project, root


@torch.no_grad()
def prepare(raw, graph, side, batch):
    complete = []
    for block in raw.split(batch):
        reference, alternate, valid = graph(pair(block) if side == 'wisig' else block)
        if not bool(valid):
            raise FloatingPointError('Nonfinite complete source references')
        complete.append((reference, alternate))
    reference, alternate = (torch.cat(values) for values in zip(*complete, strict=True))
    return FusionInput(raw, reference, alternate)


def paired_consistency(scores, confidence):
    log_probability = (scores / 2.).log_softmax(-1)
    probability = log_probability.exp()
    average = probability.mean(0).clamp_min(1.e-8)
    divergence = (probability * (log_probability - average.log())).sum(-1).mean(0)
    return (divergence * confidence).mean()


def fit(rt, side, source, ids, spawn, model, anchor, teacher, *, status=STATUS):
    started = time.monotonic()
    folder = Path(rt['run_root']) / side
    device = next(model.fusion.parameters()).device
    fit_ids, _ = cache.previous.fit_and_used(np.asarray(ids))
    clean, observed, clean_logits, received_logits = cache.load_fit(rt, side, fit_ids, device)
    batch = BATCH[side]
    with torch.no_grad():
        raw = observed[:batch]
        native = pair(raw) if side == 'wisig' else raw
        frame, valid = model.prepare(raw)
        if not bool(valid):
            raise FloatingPointError('Nonfinite full dual-branch source smoke')
        control = pre.branch_waveform(model.model, raw, anchor)
        alternate = pre.branch_waveform(model.model, raw, 3 - anchor)
        torch.testing.assert_close(frame.reference, control, rtol=0, atol=0)
        torch.testing.assert_close(frame.alternate, alternate, rtol=0, atol=0)
        torch.testing.assert_close(model(native), pair(control) if side == 'wisig' else control, rtol=0, atol=0)
        logits = teacher(torch.cat((clean[:batch], raw)))
        torch.testing.assert_close(logits, torch.cat((clean_logits[:batch], received_logits[:batch])),
                                   rtol=1.e-5, atol=1.e-5)
    print('PRACTICAL_DUAL_EXCHANGE_NATIVE_SMOKE', side, 'PASS', flush=True)

    packets = route.joint.source_io.packet_arrays(source, fit_ids, side)
    partner = pre.partner_observations(packets, fit_ids, side, spawn, practical_partner=risk.PARTNER)
    rendered = time.monotonic()
    graph = GraphCache(model.native_references, validator=validate_native_iq)
    paired = tuple(prepare(raw, graph, side, batch) for raw in (observed, partner, clean[::5]))
    with torch.no_grad():
        fixed_scores = torch.stack([torch.cat([teacher(x) for x in frame.reference.split(batch)]) for frame in paired[:2]])
    labels = clean_logits.argmax(1)
    confidence = clean_logits.softmax(1).amax(1)
    failed = fixed_scores.argmax(-1) != labels[None]
    sampler = risk.failure_sampler(np.asarray(failed.any(0).cpu().tolist(), dtype=bool))
    low = risk.low_urban_mask(len(fit_ids), device)
    prepared = time.monotonic()
    print('PRACTICAL_DUAL_EXCHANGE_REFERENCES', side, int(low.sum()), int(failed.sum()), flush=True)

    def loss(indices):
        panel = indices % len(paired[-1].received)
        selected = (indices, indices, panel)
        prepared_batch = FusionInput(*(torch.cat([x[row] for x, row in zip(fields, selected, strict=True)])
                                       for fields in zip(*paired, strict=True)))
        final = model.fusion(*prepared_batch)
        signal, clean_out = final[:2*len(indices)], final[2*len(indices):]
        scores = teacher(signal).unflatten(0, (2, len(indices)))
        recognition = risk.recognition_loss(scores, fixed_scores[:, indices], labels[indices],
                                            confidence[indices], low[:, indices])
        refs, keep = prepared_batch.reference[:len(signal)], prepared_batch.reference[len(signal):]
        preserved = pre.drift(signal, refs).reshape(2, -1) * ~failed[:, indices]
        clean_loss = pre.drift(clean_out, keep).mean()
        return (recognition + .20 * paired_consistency(scores, confidence[indices])
                + .12 * preserved.mean() / .08**2 + .35 * clean_loss / .05**2)

    route.joint.optimizer.train_steps(model.fusion, loss, device, size=len(fit_ids), batch=batch, steps=STEPS,
                                     seed=SEED, lr=.00045, label='practical-dual-exchange', dataset=side,
                                     sample_indices=sampler)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    done = time.monotonic()
    proof = dict(status=f'{status}_WEIGHTS_FROZEN', dataset=side, code_commit=rt['code_commit'],
                 source_role='U_s', fit_packets=len(fit_ids), fit_cases=list(VIEWS[1:]), steps=STEPS,
                 low_urban_views=int(low.sum()), teacher_mismatch_views=int(failed.sum()), partner_policy=list(risk.PARTNER),
                 source_tx_reads=0, source_v_reads=0, target_reads=0, reader_updated=False,
                 parameters=sum(p.numel() for p in model.fusion.parameters()), reference=route.CONTROLS[side],
                 preparation_seconds=rendered-started, reference_seconds=prepared-rendered, fit_seconds=done-prepared,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (folder/'head.pt').open('xb') as stream:
        torch.save(dict(proof=proof, weights=model.fusion.state_dict()), stream)
    write(folder/'fit.json', proof)


def worker(runtime, side):
    rt, project, _ = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for Practical exchange')
    numerical_policy()
    torch.manual_seed(SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, torch.device('cuda'))
    anchor = matched.stage.load_anchor(project, side)
    model = PracticalDualExchange(fixed, anchor).cuda().eval()
    fit(rt, side, source, ids, spawn, model, anchor, teacher)

    def predict(native):
        return model.readouts(complex_iq(native) if native.ndim == 3 else native)

    matched.predict_v(rt, project, side, model, (), teacher, modes=MODES, cases=VIEWS, count=COUNT,
                      native_prediction=predict)


def frozen(root, side, commit):
    proof = read(root/side/'fit.json')
    if (proof['status'] != f'{STATUS}_WEIGHTS_FROZEN' or proof['fit_cases'] != list(VIEWS[1:])
            or proof['source_tx_reads'] != 0 or proof['low_urban_views'] != proof['fit_packets']):
        raise ValueError('Missing the frozen Practical-only dual-view fit')
    return matched.frozen(root, side, commit, modes=MODES, steps=STEPS, cases=VIEWS, count=COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Source truth requires both frozen predictions and independent CPU scoring')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, prediction, errors) in complete.items():
        truth = matched.validation.source_truth(project, side, ids, rx)
        metrics = summarize(prediction, truth, rx, days, MODES, draws=2000, seed=matched.SEED)
        cases = matched.report_cases(prediction, truth, errors, modes=MODES, cases=VIEWS)
        for row in cases.values():
            row['fusion_paired'] = row.pop('structured_paired')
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
        for side in GPUS:
            result = read(root/side/'source-scores.json')
            if result['status'] != f'{STATUS}_SCORED' or not result['truth_last']:
                raise ValueError('Incomplete Practical exchange score')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    atomic(root/'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        action = actions.add_parser(name)
        action.add_argument('runtime', type=Path)
        if name == 'worker':
            action.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'score':score}[args.pop('action')](**args)
