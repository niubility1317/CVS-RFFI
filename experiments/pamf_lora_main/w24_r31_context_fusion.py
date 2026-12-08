"""Separate the frozen R31 context prior from its received-IQ fusion term."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path, PurePosixPath

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read, write

from .full_packet_views import source_role
from .publish import release, release_commit
from .w24_multiscale_phase import cap_chirp_edit
from .w24_native_full import DATA_RUN, W24_RUN
from .w24_observation_anchor_run import (
    DEVICE, DURA_RUN, PEER_WIENER_RUN, R31_CONTEXT_PRIOR_RUN, SOURCE, TRAIN_RUN, VIEWS,
    WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN, WIENER_PHASE_RUN, WIENER_SHAPE_RUN,
    dura_model, exact_shape_parent, source_contract, source_tools,
)
from .w24_observation_exact_fit import exact_panels
from .w24_observation_residual import chirp_shape, offband_power
from .w24_observation_residual_source import dispatch
from .w24_r31_context_prior_fit import frozen_prior, heldout, source_batches
from .w24_r31_residual_split_fit import error


RUN = '20261208-diagnostic-lora-dura-r31-context-fusion-s2026120773-r01'
REFERENCES = ('raw', 'measured', 'r31', 'prior_only')
ARMS = ('full', 'masked')
MODES = ('r31', *(f'{arm}_{reference}' for arm in ARMS for reference in REFERENCES))
METRICS = ('weighted_error', 'w24_direction_cos', 'w24_edit_power', 'w24_bounded_dose_error')


def render(terms, signal, variance):
    observed, measured, anchor, removed, active = terms
    noise = (offband_power(observed) / math.log(2.)).clamp_min(1e-8)[:, None]
    weight = noise / (variance + noise)
    for reference in (observed, measured, anchor, signal):
        posterior = reference + weight * (signal - reference)
        edit = cap_chirp_edit(chirp_shape(posterior - anchor, anchor), .5 * removed)
        yield torch.where(active[:, None], anchor + edit, anchor)


def geometry(frontend, estimate, anchor, reference, direction=None):
    truth = frontend.aperture(reference - anchor).flatten(1) if direction is None else direction
    edit = frontend.aperture(estimate - anchor).flatten(1)
    dot = (edit.conj() * truth).real.sum(-1)
    energy = edit.abs().square().sum(-1)
    cosine = dot / (edit.norm(dim=-1) * truth.norm(dim=-1)).clamp_min(1e-12)
    dose = (dot / energy.clamp_min(1e-12)).clamp(0., 1.)
    nearest = (truth - dose[:, None] * edit).abs().square().mean(-1)
    return torch.stack((error(frontend, estimate, reference), cosine, energy, nearest), dim=-1)


def runtime_config(context, commit):
    rt = {key: context[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_context_fusion', code_commit=commit,
              run_root=str(runs / RUN), release_root=str(releases / f'{RUN}-release'),
              source_root=str(releases / f'{DATA_RUN}-release' / 'data' / 'source'),
              dura_parent=str(runs / DURA_RUN), w24_release_root=str(releases / f'{W24_RUN}-release'),
              fit_root=str(runs / WIENER_SHAPE_RUN), wiener_shape_fit_root=str(runs / WIENER_SHAPE_RUN),
              context_prior_root=str(runs / R31_CONTEXT_PRIOR_RUN),
              training_release_root=str(releases / f'{TRAIN_RUN}-release'),
              wiener_debias_fit_root=str(runs / WIENER_DEBIAS_RUN),
              wiener_complex_fit_root=str(runs / WIENER_COMPLEX_RUN),
              wiener_phase_fit_root=str(runs / WIENER_PHASE_RUN), wiener_fit_root=str(runs / PEER_WIENER_RUN),
              gpu_min_free_mib=6144, allowed_gpus=[3, 7, 1, 6])
    rt['external_releases'] = [rt[key] for key in ('source_root', 'dura_parent', 'w24_release_root',
        'fit_root', 'context_prior_root', 'training_release_root', 'wiener_debias_fit_root',
        'wiener_complex_fit_root', 'wiener_phase_fit_root', 'wiener_fit_root')]
    return rt


@torch.no_grad()
def audit(rt):
    root, source, parent = (Path(rt[key]) for key in ('run_root', 'source_root', 'context_prior_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    head, threshold = exact_shape_parent(rt, contract)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    prior = frozen_prior(dict(rt, run_root=str(parent)), contract)
    fits, rows, _ = exact_panels(receivers, private=True)
    if len(rows) != 100 or np.intersect1d(fits, rows).size:
        raise ValueError('Expected the 100 disjoint R86 U holdout physical packets')
    archived = read(parent / 'source-u-holdout.json')['by_scene']

    evidence, samples = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in (VIEWS[-1], *VIEWS[:-1]):
            moments, replay = [], []
            for terms, reference in source_batches(dura, head, threshold, data, ids, receivers, scene, rows, pool):
                observed, _, anchor, _, active = terms
                direction = frontend.aperture(reference - anchor).flatten(1)
                estimates = [anchor]
                for arm in prior.arms.values():
                    rendered = tuple(render(terms, *arm.predict_prior(observed)))
                    if (not torch.equal(rendered[0], arm(*terms)[0])
                            or any(not torch.equal(wave[~active], anchor[~active]) for wave in rendered)):
                        raise ValueError('Frozen R86 original posterior or low-noise bypass changed')
                    estimates.extend(rendered)
                metrics = torch.stack([geometry(frontend, wave, anchor, reference, direction)
                                       for wave in estimates], dim=1)
                values = np.asarray(metrics.tolist(), dtype=np.float32)
                if not moments and scene == VIEWS[-1]:
                    if not active.any():
                        raise ValueError('Real low-urban smoke requires an active R31 correction')
                    if not np.isfinite(values).all():
                        raise ValueError('Real low-urban smoke produced nonfinite metrics')
                    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', R86_parity=True,
                          R31_bypass=True, F_reads=0, TX_reads=0, target_reads=0))
                    print('R31_CONTEXT_FUSION_SMOKE PASS', flush=True)
                moments.append(values)
                if scene in archived:
                    replay.append(np.asarray(heldout(frontend, terms, reference, prior).tolist(), dtype=np.float32))
            values = np.concatenate(moments)
            if values.shape != (len(rows), len(MODES), len(METRICS)) or not np.isfinite(values).all():
                raise ValueError(f'Incomplete or nonfinite source scene {scene}')
            if replay and not np.allclose(np.concatenate(replay).mean(0), archived[scene]['mean'],
                                           rtol=2e-5, atol=3e-7):
                raise ValueError(f'R86 holdout metrics failed to reproduce in {scene}')
            samples[scene] = values
            evidence[scene] = dict(mean=values.mean(0).tolist(),
                                   by_rx={name: values[receivers[rows] == name].mean(0).tolist() for name in SOURCE})
            print('R31_CONTEXT_FUSION_SCORED', scene, len(rows), flush=True)
    np.savez(root / 'source-u-by-packet.npz', receiver=receivers[rows], **samples)
    write(root / 'source-u-fusion.json', dict(status='SOURCE_U_SCORED', source_role='U_s',
          source_contract=contract['protocol'], parent=R31_CONTEXT_PRIOR_RUN, n_physical=len(rows),
          views=list(VIEWS), modes=list(MODES), metrics=list(METRICS), by_scene=evidence,
          replayed_original_scenes=[scene for scene in VIEWS if scene in archived],
          F_reads=0, TX_reads=0, V_reads=0, target_reads=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('publish', 'dispatch', 'predict-audit'))
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ssh-config', type=Path)
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.phase == 'publish':
        release(Path.cwd(), args.output, runtime_config(rt, release_commit(Path.cwd())), args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=rt['runner'], worker_file=__file__, phases=('predict-audit',))
    else:
        audit(rt)


if __name__ == '__main__':
    main()
