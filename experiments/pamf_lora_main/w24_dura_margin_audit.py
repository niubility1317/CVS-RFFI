"""Source-only LoRa counterfactuals along a frozen W24 decision margin."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path, PurePosixPath

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main
    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read, write
from .data import SOURCE, VIEWS
from .full_packet_views import native
from .runner import activate
from .w24_factor_audit import AUG_RUN, panel, score_source
from .w24_native_full import DATA_RUN, W24_RUN, classify_aperture
from .w24_native_training import DURA_RUN
from .w24_observation_anchor_run import (
    COMPLEMENT_MODES, MULTISCALE_COMPLEX_RUN, PEER_WIENER_RUN, RECEIVED_BAND_MIXER_RUN,
    RECEIVED_COMPLEMENT_RUN, RECEIVED_CONTINUATION_RUN, WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN,
    WIENER_PHASE_RUN, WIENER_SHAPE_RUN, frozen,
)
from .w24_observation_residual import keep_low_noise, observation_context, offband_power
from .w24_observation_residual_source import BATCH, DEVICE, WAVEFORM_NAMESPACE, as_iq, components, dispatch
from .w24_received_complement_fit import frozen_complement
from .w24_wide_transfer import received_aperture


RUN = '20261208-diagnostic-lora-dura-w24-margin-direction-s2026112559-r01'
CONTROLS = ('direct', 'exact_noise', 'r78', 'r79_outside', 'r79_full')
MODES = (*CONTROLS, 'exact_sensitive', 'exact_orthogonal', 'exact_orthogonal_matched',
         'learned_sensitive', 'learned_orthogonal', 'fix_sensitive', 'fix_orthogonal')
CONTRASTS = (
    ('exact_sensitive', 'r78'), ('exact_orthogonal', 'r78'),
    ('exact_sensitive', 'exact_orthogonal_matched'), ('fix_sensitive', 'r79_full'),
    ('fix_orthogonal', 'r79_full'), ('fix_sensitive', 'fix_orthogonal'),
    ('learned_sensitive', 'r78'), ('learned_orthogonal', 'r78'), ('r79_full', 'r78'),
)
MOMENTS = ('exact_energy', 'learned_energy', 'exact_sensitive_energy', 'learned_sensitive_energy',
           'signed_sensitive_ratio', 'sensitive_center_fraction', 'teacher_differs_from_base', 'matched_dose_error')


def dot(a, b):
    return (a * b).flatten(1).sum(-1)


def broadcast(amount, tensor):
    return amount.reshape((-1,) + (1,) * (tensor.ndim - 1))


def project_margin(edit, unit):
    return broadcast(dot(edit, unit), edit) * unit


def margin_direction(reader, base, exact):
    """Fixed three-point derivative of the exact-class versus baseline-rival margin."""
    with torch.no_grad():
        teacher = reader(exact)[0].argmax(1, keepdim=True)
        baseline = reader(base)[0]
        rival = baseline.scatter(1, teacher, -torch.inf).argmax(1, keepdim=True)
    with torch.enable_grad():
        points = [base.lerp(exact, t).detach().requires_grad_(True) for t in (0., .5, 1.)]
        logits = [reader(point)[0] for point in points]
        margins = [(value.gather(1, teacher) - value.gather(1, rival)).sum() for value in logits]
        first, middle, last = torch.autograd.grad(margins, points)
    direction = (first + 4 * middle + last) / 6
    unit = direction / broadcast(dot(direction, direction).sqrt().clamp_min(1e-12), direction)
    return unit, teacher[:, 0], rival[:, 0]


def audited_windows(base, exact, learned, unit):
    exact_delta, learned_delta = exact - base, learned - base
    exact_parallel, learned_parallel = (project_margin(delta, unit) for delta in (exact_delta, learned_delta))
    exact_other, learned_other = exact_delta - exact_parallel, learned_delta - learned_parallel
    ratio = dot(exact_parallel, exact_parallel).sqrt() / dot(exact_other, exact_other).sqrt().clamp_min(1e-12)
    matched = exact_other * broadcast(ratio, exact_other)
    return tuple(base + delta for delta in (
        exact_parallel, exact_other, matched, learned_parallel, learned_other,
        exact_parallel + learned_other, learned_parallel + exact_other,
    ))


def input_window(waveform):
    waveform = waveform.contiguous().view(torch.float32).cpu().tolist()
    return received_aperture(np.array(waveform, dtype=np.float32).view(np.complex64), DEVICE)


@torch.no_grad()
def evaluate(head, dura, reader, r79, threshold, raw, exact):
    scale, observed, *_, predicted = observation_context(dura, raw)
    active = offband_power(observed) > threshold
    removed = keep_low_noise(torch.zeros_like(observed), head(observed, predicted), active)
    inputs = r79.inputs(observed, observed - removed, removed, predicted)
    _, anchor, _, _, _ = inputs
    outside, full = r79.module(*inputs)
    waves = (raw, exact, *(keep_low_noise(raw, x * scale, active) for x in (anchor, outside, full)))
    direct, exact_window, base, outside_window, learned = (input_window(value) for value in waves)
    direction, teacher, _ = margin_direction(reader, base, exact_window)
    changed = audited_windows(base, exact_window, learned, direction)
    preds = np.stack([classify_aperture(reader, value) for value in (direct, exact_window, base, outside_window, learned, *changed)])

    exact_delta, learned_delta = exact_window - base, learned - base
    exact_parallel, learned_parallel = (project_margin(value, direction) for value in (exact_delta, learned_delta))
    pe, pl = (dot(value, value) for value in (exact_parallel, learned_parallel))
    ratio = dot(exact_parallel, learned_parallel) / pe.clamp_min(1e-12)
    center = exact_parallel[..., :384]
    matched = changed[2] - base
    moments = torch.stack((dot(exact_delta, exact_delta), dot(learned_delta, learned_delta), pe, pl,
                           ratio, dot(center, center) / pe.clamp_min(1e-12),
                           teacher.ne(torch.as_tensor(preds[2].tolist(), device=DEVICE)).float(),
                           (dot(matched, matched) - pe).abs()), dim=-1)
    if not direction.isfinite().all() or not moments.isfinite().all():
        raise ValueError('Nonfinite gradient or W24 counterfactual')
    return preds, moments, direction


def archived_controls(root, ids, names):
    stamp = read(root / 'source-predictions.json')
    if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
        'PREDICTIONS_FROZEN', ids, list(VIEWS), 0, 0
    ):
        raise ValueError('Expected frozen same-row source controls without truth access')
    indices = [stamp['modes'].index(name) for name in names]
    with np.load(root / 'predictions.npz', allow_pickle=False) as archive:
        return {scene: archive[scene][indices] for scene in VIEWS}


def predict(rt):
    activate(rt)
    root, source = (Path(rt[name]) for name in ('run_root', 'source_root'))
    head, dura, reader, threshold, contract = frozen(rt)
    parent_root = Path(rt['complement_root'])
    if parent_root != root.parent / RECEIVED_COMPLEMENT_RUN:
        raise ValueError('Expected the original frozen R79 release output')
    r79 = frozen_complement(dict(rt, run_root=str(parent_root)), contract, threshold, head.parent)

    def batch_readout(pairs):
        raw, exact = (as_iq(np.stack(x)) for x in zip(*pairs, strict=True))
        return evaluate(head, dura, reader, r79, threshold, raw, exact)

    packet = native(source, 'U_s', contract['counts']['U_s'])[0]
    smoke = components(WAVEFORM_NAMESPACE, VIEWS[-1], (0, SOURCE[0], packet))
    predicted, moments, direction = batch_readout([smoke])
    if (predicted.shape != (len(MODES), 1) or not direction.abs().any()
            or moments[0, -1] > 1e-5 * moments[0, 0].clamp_min(1e-10)
            or any(p.requires_grad or p.grad is not None for p in reader.parameters())):
        raise ValueError('Real source margin audit needs finite input sensitivity and matched projection energies')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0, source_truth_reads=0,
                                    classifier_frozen=True, matched_dose=True, input_gradient=True))
    print('OBSERVATION_MARGIN_AUDIT_SMOKE PASS', flush=True)

    rows, rx, ids = panel(source, contract)
    r78 = archived_controls(Path(rt['band_mixer_root']), ids, ('band_mix_local',))
    r79_controls = archived_controls(parent_root, ids, ('direct', 'exact_noise', *COMPLEMENT_MODES))
    data = native(source, 'V', contract['counts']['V'])
    jobs = [(int(i), SOURCE[int(r)], data[i]) for i, r in zip(rows, rx, strict=True)]
    predictions, waveform = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in VIEWS:
            stream = pool.map(partial(components, WAVEFORM_NAMESPACE, scene), jobs)
            guesses, moments = [], []
            for start in range(0, len(jobs), BATCH):
                batch = [next(stream) for _ in range(min(BATCH, len(jobs) - start))]
                decisions, measured, _ = batch_readout(batch)
                guesses.append(decisions)
                moments.extend(measured.tolist())
            predictions[scene] = np.concatenate(guesses, axis=1)
            frozen_choices = np.concatenate((r79_controls[scene][:2], r78[scene], r79_controls[scene][2:]))
            if not np.array_equal(predictions[scene][:len(CONTROLS)], frozen_choices):
                raise ValueError(f'Margin audit did not reproduce the five frozen decisions at {scene}')
            results = np.asarray(moments)
            meaningful = results[:, 2] > 1e-10
            waveform[scene] = dict(mean=dict(zip(MOMENTS, results.mean(0).tolist(), strict=True)),
                median_signed_ratio=float(np.median(results[meaningful, 4])) if meaningful.any() else 0.,
                sign_match=float((results[meaningful, 4] > 0).mean()) if meaningful.any() else 0.,
                sensitive_packets=int(meaningful.sum()))
            print('OBSERVATION_MARGIN_AUDIT_PREDICTED', scene, len(jobs), flush=True)
    np.savez(root / 'predictions.npz', **predictions)
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids, modes=list(MODES),
          views=list(VIEWS), waveform=waveform, source_truth_reads=0, target_reads=0))


def runtime_config(context, commit):
    rt = {key: context[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_dura_margin_audit', code_commit=commit,
              run_root=str(runs / RUN), release_root=str(releases / f'{RUN}-release'),
              source_root=str(releases / f'{DATA_RUN}-release' / 'data' / 'source'),
              classifier_root=str(runs / AUG_RUN), dura_parent=str(runs / DURA_RUN),
              w24_release_root=str(releases / f'{W24_RUN}-release'), fit_root=str(runs / MULTISCALE_COMPLEX_RUN),
              complement_root=str(runs / RECEIVED_COMPLEMENT_RUN), band_mixer_root=str(runs / RECEIVED_BAND_MIXER_RUN),
              continuation_root=str(runs / RECEIVED_CONTINUATION_RUN), wiener_shape_fit_root=str(runs / WIENER_SHAPE_RUN),
              wiener_debias_fit_root=str(runs / WIENER_DEBIAS_RUN), wiener_complex_fit_root=str(runs / WIENER_COMPLEX_RUN),
              wiener_phase_fit_root=str(runs / WIENER_PHASE_RUN), wiener_fit_root=str(runs / PEER_WIENER_RUN),
              wiener_exact_shape=True, paired_identity=True, peer_reference=True, expanded_peer=True,
              center_phase=True, noise_redraw=True, multiscale_phase=True, signature_phase=True,
              signature_distill=True, recovery_cross_channel=True, complex_shape=True, allowed_gpus=[3, 7, 0, 2, 6])
    rt['external_releases'] = [rt[key] for key in ('source_root', 'classifier_root', 'dura_parent', 'w24_release_root',
        'fit_root', 'complement_root', 'band_mixer_root', 'continuation_root', 'wiener_shape_fit_root',
        'wiener_debias_fit_root', 'wiener_complex_fit_root', 'wiener_phase_fit_root', 'wiener_fit_root')]
    return rt


def main():
    from .publish import release, release_commit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('publish', 'dispatch', 'predict-audit', 'score-audit'))
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ssh-config', type=Path)
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.phase == 'publish':
        release(Path.cwd(), args.output, runtime_config(rt, release_commit(Path.cwd())), args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=__spec__.name, worker_file=__file__, phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        predict(rt)
    else:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise ValueError('Independent source truth scorer requires a CPU-only process')
        score_source(args.runtime, modes=MODES, contrasts=CONTRASTS)


if __name__ == '__main__':
    main()
