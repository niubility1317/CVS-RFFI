"""Source-only W24 counterfactuals for the complete frozen R89 repair family."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import combinations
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
from .publish import release, release_commit
from .runner import activate
from .w24_factor_audit import AUG_RUN, panel
from .w24_native_full import DATA_RUN, W24_RUN
from .w24_observation_anchor_run import (
    DURA_RUN, PEER_WIENER_RUN, PHASE_ANCHOR_MODE, R31_DIRECTION_MODES, R31_DIRECTION_RUN,
    R31_RISK_MIX_MODES, R31_RISK_MIX_RUN, WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN,
    WIENER_PHASE_RUN, WIENER_SHAPE_RUN, frozen,
)
from .w24_observation_aperture_audit import native_aperture, native_numpy, readout
from .w24_observation_context_audit import score
from .w24_observation_residual import keep_low_noise
from .w24_observation_residual_source import BATCH, WAVEFORM_NAMESPACE, as_iq, components, dispatch
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_risk_mix_fit import frozen_risk_mix


RUN = '20261208-diagnostic-lora-dura-r31-risk-span-s2026120773-r01'
TILE = 24
CONTROLS = ('direct', 'exact_noise', PHASE_ANCHOR_MODE, *R31_DIRECTION_MODES, *R31_RISK_MIX_MODES)
ORACLES = ('oracle_packet_convex', 'oracle_window_convex', 'oracle_window_span', 'oracle_same_norm')
MODES = (*CONTROLS, *ORACLES)
MENUS = {
    'frozen_menu': (PHASE_ANCHOR_MODE, *R31_DIRECTION_MODES, *R31_RISK_MIX_MODES),
    'span_menu': (PHASE_ANCHOR_MODE, *R31_RISK_MIX_MODES, *ORACLES[:3]),
}


def gram(vertices, truth):
    vertices = np.asarray(vertices, dtype=np.complex128)
    truth = np.asarray(truth, dtype=np.complex128)
    pair = np.einsum('...id,...jd->...ij', vertices.conj(), vertices).real
    overlap = np.einsum('...id,...d->...i', vertices.conj(), truth).real
    return pair, overlap


def real_coefficients(directions, truth):
    """Normalize each complex direction before a real least-squares solve."""
    directions = np.asarray(directions, dtype=np.complex128)
    truth = np.asarray(truth, dtype=np.complex128)
    norm = np.linalg.norm(directions, axis=-1, keepdims=True)
    scale = np.where(norm > 0., norm, 1.)
    unit = directions / scale
    design = np.concatenate((unit.real, unit.imag), axis=-1).swapaxes(-1, -2)
    target = np.concatenate((truth.real, truth.imag), axis=-1)
    coefficients = (np.linalg.pinv(design, rcond=1e-10) @ target[..., None])[..., 0]
    return coefficients / scale[..., 0]


def convex_projection(directions, truth):
    """Project onto the convex hull of zero and the three complex directions."""
    vertices = np.concatenate((np.zeros_like(directions[..., :1, :]), directions), axis=-2).astype(np.complex128)
    pair, overlap = gram(vertices, truth)
    width = vertices.shape[-2]
    best = np.zeros_like(overlap)
    best[..., 0] = 1.
    risk = np.zeros_like(overlap[..., 0])
    for size in range(1, width + 1):
        for face in combinations(range(width), size):
            block = pair[..., face, :][..., :, face]
            dot = overlap[..., face]
            if size == 1:
                candidate = np.ones_like(dot)
                legal = True
            else:
                origin = vertices[..., face[0], :]
                offsets = vertices[..., face[1:], :] - origin[..., None, :]
                tail = real_coefficients(offsets, truth - origin)
                candidate = np.concatenate((1. - tail.sum(-1, keepdims=True), tail), axis=-1)
                legal = (candidate >= -1e-9).all(-1)
                candidate = candidate.clip(0.)
                candidate /= candidate.sum(-1, keepdims=True)
            proposed = ((candidate[..., None, :] @ block) @ candidate[..., :, None])[..., 0, 0]
            proposed -= 2 * (candidate * dot).sum(-1)
            update = legal & (proposed < risk)
            best[update] = 0.
            for slot, vertex in enumerate(face):
                best[..., vertex] = np.where(update, candidate[..., slot], best[..., vertex])
            risk = np.where(update, proposed, risk)
    return (best[..., None, :] @ vertices)[..., 0, :].astype(directions.dtype)


def span_projection(directions, truth):
    weight = real_coefficients(directions, truth)
    return (weight[..., None, :] @ directions)[..., 0, :].astype(directions.dtype)


def counterfactuals(anchor, exact, candidates, window, active):
    delta = np.stack(candidates, axis=1) - anchor[:, None]
    truth = exact - anchor
    batch, chirps, samples = anchor.shape
    packet = convex_projection(delta.reshape(batch, len(candidates), -1), truth.reshape(batch, -1)).reshape(anchor.shape)
    tile_shape = batch, chirps, samples // TILE, TILE
    local_basis = delta.reshape(batch, len(candidates), *tile_shape[1:]).transpose(0, 2, 3, 1, 4)
    local_truth = truth.reshape(tile_shape)
    windowed = convex_projection(local_basis, local_truth).reshape(anchor.shape)
    free = span_projection(local_basis, local_truth).reshape(anchor.shape)
    norm = np.linalg.norm((window - anchor).reshape(tile_shape), axis=-1, keepdims=True)
    reference_norm = np.linalg.norm(local_truth, axis=-1, keepdims=True)
    direction = (local_truth * (norm / reference_norm.clip(1e-12))).reshape(anchor.shape)
    edits = packet, windowed, free, direction
    return tuple(np.where(active[:, None, None], anchor + edit, anchor) for edit in edits)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, model, raw, exact):
    terms, scale = r31_terms(dura, head, threshold, raw)
    anchor, active = terms[2], terms[-1]
    waves = (raw, exact, *(keep_low_noise(raw, wave * scale, active) for wave in (anchor, *model(*terms))))
    controls = tuple(native_aperture(native_numpy(wave)) for wave in waves)
    _, ideal, base, *learned = controls
    oracles = counterfactuals(base, ideal, learned[:len(R31_DIRECTION_MODES)], learned[-1], np.asarray(active.tolist()))
    scored = (*controls, *oracles)
    energy = np.mean(np.abs(ideal)**2, axis=(1, 2)).clip(1e-12)
    errors = np.stack([np.mean(np.abs(wave - ideal)**2, axis=(1, 2)) / energy for wave in scored], axis=1)
    base_risk = errors[:, MODES.index(PHASE_ANCHOR_MODE)]
    ordered = np.column_stack((base_risk, errors[:, len(CONTROLS):len(CONTROLS) + 3]))
    if not np.isfinite(errors).all() or np.any(np.diff(ordered, axis=-1) > 2e-6):
        raise ValueError('Convex, segmented, and free W24 risk nesting failed')
    return np.stack([readout(reader, wave) for wave in scored]), errors


@torch.no_grad()
def predict(rt):
    activate(rt)
    root, source, old = (Path(rt[key]) for key in ('run_root', 'source_root', 'risk_mix_root'))
    head, dura, reader, threshold, contract = frozen(rt)
    model = frozen_risk_mix(dict(rt, run_root=str(old)), contract)

    def run(batch):
        raw, exact = (as_iq(np.stack(values)) for values in zip(*batch, strict=True))
        return evaluate(head, dura, reader, threshold, model, raw, exact)

    packet = native(source, 'U_s', contract['counts']['U_s'])[0]
    sanity, _ = run([components(WAVEFORM_NAMESPACE, VIEWS[-1], (0, SOURCE[0], packet))])
    if sanity.shape != (len(MODES), 1):
        raise ValueError('Real source risk span did not emit all readouts')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0, risk_nesting=True))
    print('R31_RISK_SPAN_SMOKE PASS', flush=True)

    rows, rx, ids = panel(source, contract)
    stamp = read(old / 'source-predictions.json')
    if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
        'PREDICTIONS_FROZEN', ids, list(VIEWS), 0, 0,
    ):
        raise ValueError('R89 frozen control records differ from the fixed source panel')
    selected = [stamp['modes'].index(key) for key in CONTROLS]
    with np.load(old / 'predictions.npz', allow_pickle=False) as archive:
        archived = {view: archive[view][selected] for view in VIEWS}
    data = native(source, 'V', contract['counts']['V'])
    packets = [(int(i), SOURCE[int(j)], data[i]) for i, j in zip(rows, rx, strict=True)]
    predictions, errors = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for view in VIEWS:
            tasks = pool.map(partial(components, WAVEFORM_NAMESPACE, view), packets)
            results = [run([next(tasks) for _ in range(min(BATCH, len(rows) - start))])
                       for start in range(0, len(rows), BATCH)]
            guesses, risk = zip(*results, strict=True)
            predictions[view] = np.concatenate(guesses, axis=1)
            if not np.array_equal(predictions[view][:len(CONTROLS)], archived[view]):
                raise ValueError(f'Archived R89 controls differ in {view}')
            errors[view] = np.concatenate(risk).mean(0).tolist()
            print('R31_RISK_SPAN_PREDICTED', view, len(rows), flush=True)
    np.savez(root / 'predictions.npz', **predictions)
    write(root / 'waveform.json', dict(metrics=list(MODES), by_scene=errors, target_reads=0))
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(MODES), views=list(VIEWS), source_truth_reads=0, target_reads=0))


def runtime_config(context, commit):
    rt = {key: context[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_risk_span', code_commit=commit,
              run_root=str(runs / RUN), release_root=str(releases / f'{RUN}-release'),
              source_root=str(releases / f'{DATA_RUN}-release' / 'data' / 'source'),
              classifier_root=str(runs / AUG_RUN), dura_parent=str(runs / DURA_RUN),
              w24_release_root=str(releases / f'{W24_RUN}-release'), fit_root=str(runs / WIENER_SHAPE_RUN),
              direction_root=str(runs / R31_DIRECTION_RUN), risk_mix_root=str(runs / R31_RISK_MIX_RUN),
              wiener_debias_fit_root=str(runs / WIENER_DEBIAS_RUN),
              wiener_complex_fit_root=str(runs / WIENER_COMPLEX_RUN),
              wiener_phase_fit_root=str(runs / WIENER_PHASE_RUN), wiener_fit_root=str(runs / PEER_WIENER_RUN),
              wiener_shape=True, paired_identity=True, peer_reference=True, expanded_peer=True, noise_redraw=True,
              center_phase=True, phase_anchor=True, gpu_min_free_mib=6144, allowed_gpus=[7, 3, 1, 6])
    rt['external_releases'] = [rt[key] for key in ('source_root', 'classifier_root', 'dura_parent', 'w24_release_root',
        'fit_root', 'direction_root', 'risk_mix_root', 'wiener_debias_fit_root', 'wiener_complex_fit_root',
        'wiener_phase_fit_root', 'wiener_fit_root')]
    return rt


def main():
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
        dispatch(args.runtime, rt, worker_module=rt['runner'], worker_file=__file__,
                 phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        predict(rt)
    else:
        score(rt, scenes=VIEWS, modes=MODES, reference=PHASE_ANCHOR_MODE, menus=MENUS)


if __name__ == '__main__':
    main()
