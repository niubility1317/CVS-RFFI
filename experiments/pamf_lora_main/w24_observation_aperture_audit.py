"""Locate recognition loss inside the fixed native W24 input aperture."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.ndimage import uniform_filter1d
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read, tensor, write

from .data import SOURCE, VIEWS
from .full_packet_views import native
from .runner import activate
from .w24_aperture_noise_audit import CENTER, center_rms, model_iq, native_aperture
from .w24_factor_audit import AUG_RUN, panel
from .w24_native_full import DATA_RUN, W24_RUN, classify_aperture
from .w24_native_training import DURA_RUN
from .w24_observation_anchor_run import COHERENT_PHASE_RUN, EXPANDED_RUN, PEER_WIENER_RUN, frozen
from .w24_observation_context_audit import SCENES, score
from .w24_observation_residual import CHIRP_POINTS, keep_low_noise, observation_context, offband_power, peer_reference
from .w24_observation_residual_source import (
    BATCH, DEVICE, WAVEFORM_NAMESPACE, as_iq, components, dispatch,
)


RUN = '20261207-diagnostic-lora-dura-w24-aperture-gap-s2026112559-r01'
PHASE_DETAIL_RUN = '20261207-diagnostic-lora-dura-w24-phase-detail-s2026112559-r01'
COHERENCE_DOSE_RUN = '20261207-diagnostic-lora-dura-w24-coherence-dose-s2026112559-r01'
WIENER_COMPONENT_RUN = '20261208-diagnostic-lora-dura-wiener-components-s2026112559-r01'
BASE = ('direct', 'exact_noise', 'chirp_noise_only')
MODES = (*BASE, 'exact_center_learned_edges', 'learned_center_exact_edges',
         'learned_center_raw_edges', 'raw_center_learned_edges', 'exact_magnitude', 'exact_phase')
PHASE_DETAIL_MODES = (*BASE, 'exact_center_phase', 'slow_center_phase', 'fast_center_phase')
COHERENCE_DOSE_MODES = (*BASE, 'raw_exact_center_phase', 'peer_fixed_dose', 'peer_oracle_dose', 'learned_oracle_dose')
WIENER_COMPONENT_MODES = (
    *BASE, 'exact_center', 'exact_edges', 'exact_center_magnitude', 'exact_center_phase',
    'exact_slow_center_phase', 'exact_fast_center_phase', 'raw_center_phase',
)


def interventions(raw, ideal, learned):
    center, edges = slice(None, CENTER), slice(CENTER, None)
    for interior, boundary in ((ideal, learned), (learned, ideal), (learned, raw), (raw, learned)):
        yield np.concatenate((interior[..., center], boundary[..., edges]), axis=-1)
    yield np.abs(ideal) * np.exp(1j * np.angle(learned))
    yield np.abs(learned) * np.exp(1j * np.angle(ideal))


def phase_detail_interventions(ideal, learned):
    center = learned[..., :CENTER]
    correction = ideal[..., :CENTER] * center.conj()
    average = uniform_filter1d(correction, size=9, axis=-1, mode='nearest')
    full, slow = np.exp(1j * np.angle(correction)), np.exp(1j * np.angle(average))
    boundary = learned[..., CENTER:]
    return tuple(np.concatenate((center * shift, boundary), axis=-1)
                 for shift in (full, slow, full * slow.conj()))


def wiener_component_interventions(raw, ideal, learned):
    center = learned[..., :CENTER]
    boundary = learned[..., CENTER:]
    exact = ideal[..., :CENTER]
    yield np.concatenate((exact, boundary), axis=-1)
    yield np.concatenate((center, ideal[..., CENTER:]), axis=-1)
    yield np.concatenate((np.abs(exact) * np.exp(1j * np.angle(center)), boundary), axis=-1)
    yield from phase_detail_interventions(ideal, learned)
    raw_center_phase = np.exp(1j * np.angle(raw[..., :CENTER]))
    yield np.concatenate((np.abs(center) * raw_center_phase, boundary), axis=-1)


def oracle_phase_dose(observed, direction, ideal):
    """Choose a nonnegative phase dose per chirp, retaining raw magnitude and edges."""
    center, edges = observed[..., :CENTER], observed[..., CENTER:]
    phase = np.angle(direction[..., :CENTER] * center.conj())
    reference = ideal[..., :CENTER] * center.conj()
    doses = np.asarray([0, .25, .5, 1., 1.5, 2.], dtype=center.real.dtype)
    rotation = np.exp(1j * phase[..., None] * doses)
    score = (reference[..., None].conj() * rotation).real.sum(-2)
    selected = doses[score.argmax(-1)]
    return tuple(np.concatenate((center * np.exp(1j * phase * dose), edges), axis=-1)
                 for dose in (1., selected[..., None]))


def aperture_modes(rt):
    if rt.get('wiener_components', False):
        return WIENER_COMPONENT_MODES
    if rt.get('coherence_dose', False):
        return COHERENCE_DOSE_MODES
    return PHASE_DETAIL_MODES if rt.get('phase_detail', False) else MODES


def readout(reader, aperture):
    return classify_aperture(reader, tensor(model_iq(aperture, center_rms(aperture)), DEVICE))


def native_numpy(waveform):
    values = waveform.contiguous().view(torch.float32).cpu().tolist()
    return np.asarray(values, dtype=np.float32).view(np.complex64)


def studied_waveforms(reader, head, dura, threshold, raw, ideal, *,
                      phase_detail=False, coherence_dose=False, wiener_components=False):
    signal = as_iq(raw)
    scale, y, *_, predicted = observation_context(dura, signal)
    edit = head(y, predicted)
    adjusted = keep_low_noise(signal, (y - edit) * scale, offband_power(y) > threshold)
    apertures = tuple(native_aperture(x) for x in (raw, ideal, native_numpy(adjusted)))
    if wiener_components:
        variants = wiener_component_interventions(*apertures)
    elif coherence_dose:
        chirps = y.unflatten(-1, (8, CHIRP_POINTS)) * head.chirp.conj()
        peer, _ = peer_reference(chirps)
        angle = head.correction_angle(chirps, peer, torch.ones_like(chirps.real)).flatten(-2)
        peer_aperture = native_aperture(native_numpy(signal * torch.polar(torch.ones_like(angle), angle)))
        observed, exact, learned = apertures
        fixed, oracle = oracle_phase_dose(observed, peer_aperture, exact)
        _, learned_oracle = oracle_phase_dose(observed, learned, exact)
        exact_center, *_ = phase_detail_interventions(exact, observed)
        variants = (exact_center, fixed, oracle, learned_oracle)
    else:
        variants = phase_detail_interventions(*apertures[1:]) if phase_detail else interventions(*apertures)
    return np.stack([readout(reader, ap) for ap in (*apertures, *variants)])


@torch.no_grad()
def predict(rt):
    root, source, baseline = (Path(rt[k]) for k in ('run_root', 'source_root', 'fit_root'))
    head, dura, reader, threshold, contract = frozen(rt)
    modes = aperture_modes(rt)
    evaluate = partial(studied_waveforms, reader, head, dura, threshold,
                       phase_detail=rt.get('phase_detail', False), coherence_dose=rt.get('coherence_dose', False),
                       wiener_components=rt.get('wiener_components', False))
    u = native(source, 'U_s', contract['counts']['U_s'])[0]
    y, s = components(WAVEFORM_NAMESPACE, SCENES[-1], (0, SOURCE[0], u))
    case = evaluate(y[None].astype(np.complex64), s[None])
    if case.shape != (len(modes), 1):
        raise ValueError('True source checkpoint aperture smoke failed')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0))
    print('W24_APERTURE_GAP_SMOKE PASS', flush=True)

    rows, rx, ids = panel(source, contract)
    stamp = read(baseline / 'source-predictions.json')
    if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
        'PREDICTIONS_FROZEN', ids, list(VIEWS), 0, 0
    ):
        raise ValueError('Expected frozen matched learned and oracle controls')
    selected = [stamp['modes'].index(name) for name in BASE]
    data = native(source, 'V', contract['counts']['V'])
    jobs = [(int(i), SOURCE[int(r)], data[i]) for i, r in zip(rows, rx, strict=True)]
    predictions = {}
    with np.load(baseline / 'predictions.npz', allow_pickle=False) as old, ThreadPoolExecutor(max_workers=6) as pool:
        for scene in SCENES:
            stream = pool.map(partial(components, WAVEFORM_NAMESPACE, scene), jobs)
            outcomes = []
            for start in range(0, len(jobs), BATCH):
                y, s = (np.asarray(x, dtype=np.complex64) for x in
                        zip(*(next(stream) for _ in range(min(BATCH, len(jobs) - start))), strict=True))
                outcomes.append(evaluate(y, s))
            case = np.concatenate(outcomes, axis=1)
            if not np.array_equal(case[:len(BASE)], old[scene][selected]):
                raise ValueError(f'W24 aperture baseline changed at {scene}')
            predictions[scene] = case
            print('W24_APERTURE_GAP_PREDICTED', scene, len(jobs), flush=True)
    np.savez(root / 'predictions.npz', **predictions)
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(modes), views=list(SCENES), source_truth_reads=0, target_reads=0))


def main():
    from .publish import release, release_commit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('publish', 'dispatch', 'predict-audit', 'score-audit'))
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ssh-config', type=Path)
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument('--phase-detail', action='store_true')
    diagnostic.add_argument('--coherence-dose', action='store_true')
    diagnostic.add_argument('--wiener-components', action='store_true')
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.phase == 'publish':
        rt = {k: rt[k] for k in ('project', 'python', 'frozen_sources')}
        project = PurePosixPath(rt['project'])
        runs, releases = project / 'runs', project / 'releases'
        if args.wiener_components:
            run, baseline = WIENER_COMPONENT_RUN, PEER_WIENER_RUN
        elif args.coherence_dose:
            run, baseline = COHERENCE_DOSE_RUN, COHERENT_PHASE_RUN
        else:
            run, baseline = PHASE_DETAIL_RUN if args.phase_detail else RUN, EXPANDED_RUN
        rt.update(run_id=run, runner=__spec__.name, code_commit=release_commit(Path.cwd()),
                  run_root=str(runs / run), release_root=str(releases / f'{run}-release'),
                  source_root=str(releases / f'{DATA_RUN}-release' / 'data' / 'source'),
                  classifier_root=str(runs / AUG_RUN), dura_parent=str(runs / DURA_RUN),
                  fit_root=str(runs / baseline), peer_reference=True, expanded_peer=not args.coherence_dose,
                  paired_identity=True, center_phase=args.coherence_dose or args.wiener_components,
                  local_phase=args.coherence_dose,
                  slow_phase=args.coherence_dose, coherent_phase=args.coherence_dose,
                  w24_release_root=str(releases / f'{W24_RUN}-release'),
                  phase_detail=args.phase_detail, coherence_dose=args.coherence_dose,
                  wiener_components=args.wiener_components, peer_wiener=args.wiener_components,
                  allowed_gpus=[7, 0, 2, 6] if args.coherence_dose else [0, 2, 6, 7])
        rt['external_releases'] = [rt[k] for k in ('source_root', 'classifier_root', 'dura_parent',
                                   'fit_root', 'w24_release_root')]
        release(Path.cwd(), args.output, rt, args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=__spec__.name, worker_file=__file__,
                 phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        activate(rt)
        predict(rt)
    else:
        score(rt, modes=aperture_modes(rt), reference='chirp_noise_only')


if __name__ == '__main__':
    main()
