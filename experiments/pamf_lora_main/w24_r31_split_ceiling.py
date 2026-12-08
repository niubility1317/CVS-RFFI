"""Source-only dose and direction audit of the two frozen R31 residual heads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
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
from .w24_native_training import DURA_RUN
from .w24_observation_anchor_run import (
    PEER_WIENER_RUN, R31_RELIABILITY_RUN, R31_SPLIT_RUN, WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN,
    WIENER_PHASE_RUN, WIENER_SHAPE_RUN, frozen,
)
from .w24_observation_aperture_audit import native_aperture, native_numpy, readout
from .w24_observation_context_audit import score
from .w24_observation_residual import keep_low_noise
from .w24_observation_residual_source import BATCH, WAVEFORM_NAMESPACE, as_iq, components, dispatch
from .w24_r31_residual_split_fit import frozen_split, r31_terms


RUN = '20261208-diagnostic-lora-dura-r31-split-ceiling-s2026112559-r01'
READOUTS = ('stable', 'total', 'half', 'box', 'span', 'matched_exact')
MODES = ('direct', 'exact_noise', 'r31', *(f'{arm}_{mode}' for arm in ('fixed', 'weighted') for mode in READOUTS))
MENUS = {
    'fixed_dose_menu': ('r31', 'fixed_stable', 'fixed_total', 'fixed_half', 'fixed_box', 'fixed_span'),
    'weighted_dose_menu': ('r31', 'weighted_stable', 'weighted_total', 'weighted_half', 'weighted_box', 'weighted_span'),
}
CONTROL_NAMES = (
    ('direct', 'exact_noise', 'phase_anchored', 'r31_repeatable_only', 'r31_split_total'),
    ('direct', 'exact_noise', 'phase_anchored', 'r31_reliable_repeatable', 'r31_reliable_total'),
)


def optimal_doses(stable, innovation, truth):
    """Fit two real gains independently for each chirp in the linear W24 aperture."""
    basis = np.stack((stable, innovation), axis=-2).astype(np.complex128)
    gram = (basis @ basis.conj().swapaxes(-1, -2)).real
    rhs = (basis.conj() @ truth[..., None]).real[..., 0]
    g0, g1 = gram[..., 0, 0], gram[..., 1, 1]
    cross = gram[..., 0, 1]
    # Normalize direction lengths before deciding numerical rank. Low dose does not imply a missing direction.
    norms = np.sqrt(np.stack((g0, g1), axis=-1))
    scales = np.where(norms > 0, norms, 1.)
    unit_gram = gram / (scales[..., None, :] * scales[..., :, None])
    unit_rhs = rhs / scales
    unit_fit = (np.linalg.pinv(unit_gram, rcond=64 * np.finfo(np.float64).eps, hermitian=True)
                @ unit_rhs[..., None])[..., 0]
    free = unit_fit / scales
    denom0, denom1 = (np.where(g > 0, g, 1.) for g in (g0, g1))
    edges = [np.where(((free >= 0) & (free <= 1)).all(-1, keepdims=True), free, 0)]
    for fixed in (0., 1.):
        other = np.clip((rhs[..., 1] - fixed * cross) / denom1, 0, 1)
        edges.append(np.stack((np.full_like(other, fixed), other), axis=-1))
        other = np.clip((rhs[..., 0] - fixed * cross) / denom0, 0, 1)
        edges.append(np.stack((other, np.full_like(other, fixed)), axis=-1))
    bank = np.stack(edges, axis=-2)
    risk = ((bank @ gram) * bank).sum(-1) - 2 * (bank * rhs[..., None, :]).sum(-1)
    best = np.take_along_axis(bank, risk.argmin(-1)[..., None, None], axis=-2)[..., 0, :]
    boxed, span = ((weights[..., None, :] @ basis)[..., 0, :].astype(stable.dtype) for weights in (best, free))
    return boxed, span


def arm_apertures(terms, weights, scale, raw, base, ideal):
    stable, innovation = weights.arms['split'](*terms)
    anchor, active = terms[2], terms[-1]
    native = (keep_low_noise(raw, wave * scale, active)
              for wave in (anchor + stable, anchor + stable + innovation, anchor + .5 * (stable + innovation)))
    rendered = tuple(native_aperture(native_numpy(wave)) for wave in native)
    first, second = (native_aperture(native_numpy(wave * scale)) for wave in (stable, innovation))
    truth = ideal - base
    boxed, span = optimal_doses(first, second, truth)
    size = np.linalg.norm(first + second, axis=-1, keepdims=True)
    matched = truth * (size / np.maximum(np.linalg.norm(truth, axis=-1, keepdims=True), 1e-12))
    return (*rendered, base + boxed, base + span, base + matched)


@torch.no_grad()
def evaluate(head, dura, threshold, reader, fixed, weighted, raw, exact):
    terms, scale = r31_terms(dura, head, threshold, raw)
    anchored = keep_low_noise(raw, terms[2] * scale, terms[-1])
    observed, ideal, base = (native_aperture(native_numpy(wave)) for wave in (raw, exact, anchored))
    candidates = (observed, ideal, base,
                  *arm_apertures(terms, fixed, scale, raw, base, ideal),
                  *arm_apertures(terms, weighted, scale, raw, base, ideal))
    predictions = np.stack([readout(reader, wave) for wave in candidates])
    power = np.mean(np.abs(ideal)**2, axis=(1, 2)).clip(1e-12)
    error = np.stack([np.mean(np.abs(wave - ideal)**2, axis=(1, 2)) / power
                      for wave in candidates], axis=1)
    if not np.isfinite(error).all():
        raise ValueError('Nonfinite source aperture projection')
    return predictions, error


@torch.no_grad()
def predict(rt):
    activate(rt)
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    head, dura, reader, threshold, contract = frozen(rt)
    folders = [Path(rt[key]) for key in ('fixed_root', 'weighted_root')]
    fixed, weighted = (frozen_split(dict(rt, run_root=str(path), r31_reliability=weight), contract)
                       for path, weight in zip(folders, (False, True), strict=True))

    def run(batch):
        raw, exact = (as_iq(np.stack(column)) for column in zip(*batch, strict=True))
        return evaluate(head, dura, threshold, reader, fixed, weighted, raw, exact)

    packet = native(source, 'U_s', contract['counts']['U_s'])[0]
    sanity, error = run([components(WAVEFORM_NAMESPACE, VIEWS[-1], (0, SOURCE[0], packet))])
    if sanity.shape != (len(MODES), 1) or not np.isfinite(error).all():
        raise ValueError('Real source dose smoke did not emit all readouts')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0))
    print('R31_SPLIT_CEILING_SMOKE PASS', flush=True)

    rows, rx, ids = panel(source, contract)
    old_predictions = []
    for folder, names in zip(folders, CONTROL_NAMES, strict=True):
        stamp = read(folder / 'source-predictions.json')
        if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
            'PREDICTIONS_FROZEN', ids, list(VIEWS), 0, 0,
        ):
            raise ValueError('Expected frozen same-packet R31 source controls')
        selected = [stamp['modes'].index(name) for name in names]
        with np.load(folder / 'predictions.npz', allow_pickle=False) as archive:
            old_predictions.append({view: archive[view][selected] for view in VIEWS})

    data = native(source, 'V', contract['counts']['V'])
    packets = [(int(i), SOURCE[int(j)], data[i]) for i, j in zip(rows, rx, strict=True)]
    result, metrics = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for view in VIEWS:
            stream = pool.map(partial(components, WAVEFORM_NAMESPACE, view), packets)
            stages, errors = [], []
            for pos in range(0, len(rows), BATCH):
                decisions, error = run([next(stream) for _ in range(min(BATCH, len(rows) - pos))])
                stages.append(decisions)
                errors.append(error)
            result[view] = np.concatenate(stages, axis=1)
            metrics[view] = np.concatenate(errors).mean(0).tolist()
            for arm, history in zip(('fixed', 'weighted'), old_predictions, strict=True):
                columns = [MODES.index(k) for k in ('direct', 'exact_noise', 'r31', f'{arm}_stable', f'{arm}_total')]
                if not np.array_equal(result[view][columns], history[view]):
                    raise ValueError(f'{arm} control did not reproduce its archived source decisions in {view}')
            print('R31_SPLIT_CEILING_PREDICTED', view, len(rows), flush=True)
    np.savez(root / 'predictions.npz', **result)
    write(root / 'waveform.json', dict(metrics=list(MODES), by_scene=metrics, target_reads=0))
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(MODES), views=list(VIEWS), source_truth_reads=0, target_reads=0))


def runtime_config(context, commit):
    rt = {key: context[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_split_ceiling', code_commit=commit,
              run_root=str(runs / RUN), release_root=str(releases / f'{RUN}-release'),
              source_root=str(releases / f'{DATA_RUN}-release' / 'data' / 'source'),
              classifier_root=str(runs / AUG_RUN), dura_parent=str(runs / DURA_RUN),
              w24_release_root=str(releases / f'{W24_RUN}-release'), fit_root=str(runs / WIENER_SHAPE_RUN),
              fixed_root=str(runs / R31_SPLIT_RUN), weighted_root=str(runs / R31_RELIABILITY_RUN),
              wiener_debias_fit_root=str(runs / WIENER_DEBIAS_RUN),
              wiener_complex_fit_root=str(runs / WIENER_COMPLEX_RUN),
              wiener_phase_fit_root=str(runs / WIENER_PHASE_RUN), wiener_fit_root=str(runs / PEER_WIENER_RUN),
              wiener_shape=True, paired_identity=True, peer_reference=True, expanded_peer=True, noise_redraw=True,
              center_phase=True, phase_anchor=True, gpu_min_free_mib=6144, allowed_gpus=[3, 1, 7, 6, 0, 2])
    rt['external_releases'] = [rt[key] for key in ('source_root', 'classifier_root', 'dura_parent', 'w24_release_root',
        'fit_root', 'fixed_root', 'weighted_root', 'wiener_debias_fit_root', 'wiener_complex_fit_root',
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
        score(rt, scenes=VIEWS, modes=MODES, reference='r31', menus=MENUS)


if __name__ == '__main__':
    main()
