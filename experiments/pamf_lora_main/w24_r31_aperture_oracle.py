"""Measure source-only exact full and complementary W24 repairs under native limits."""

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
from .w24_factor_audit import panel
from .w24_observation_anchor_run import PHASE_ANCHOR_MODE, R31_APERTURE_BASE_RUN, TRAIN_RUN, frozen
from .w24_observation_aperture_audit import native_aperture, native_numpy, readout
from .w24_observation_context_audit import score
from .w24_observation_residual import CHIRP_POINTS, keep_low_noise
from .w24_observation_residual_source import BATCH, WAVEFORM_NAMESPACE, as_iq, components, dispatch
from .w24_r31_aperture_complement import native_edit, restrict, shape_inputs
from .w24_r31_aperture_complement_fit import frozen_aperture_complement
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_risk_span import runtime_config as span_runtime


RUN = '20261208-diagnostic-lora-dura-r31-aperture-comp-oracle-s2026120773-r01'
SCENES = (VIEWS[0], VIEWS[1], VIEWS[-1])
CONTROLS = ('direct', 'exact_noise', PHASE_ANCHOR_MODE, 'r31_window_risk_mix', 'r31_w24_full', 'r31_w24_complement')
EXACT = tuple(f'{start}_{mode}' for start in ('r31','r89') for mode in ('oracle_full','oracle_complement','oracle_matched'))
MODES = (*CONTROLS, *EXACT)


def match_norm(edit, learned):
    shape = edit.unflatten(-1, (-1, CHIRP_POINTS))
    limit = learned.reshape_as(shape).norm(dim=-1, keepdim=True)
    weight = (limit / shape.norm(dim=-1, keepdim=True).clamp_min(1e-10)).clamp_max(1.)
    return (shape * weight).flatten(-2)


def exact_views(aperture, inputs, base, target, anchor, removed, learned_dose):
    _, _, _, budget, active, all_gains, free_gains, span = inputs
    delta = target - base
    full = restrict(delta, all_gains, budget, active)
    outside = restrict(delta, free_gains, budget, active, span)
    full, outside = (native_edit(aperture, edit, removed) for edit in (full, outside))
    return anchor + full, anchor + outside, anchor + match_norm(outside, learned_dose)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, model, raw, reference):
    terms, scale = r31_terms(dura, head, threshold, raw)
    anchor, active = terms[2], terms[-1]
    family = model.parent(*terms)
    inputs, base = shape_inputs(model.aperture, terms, family, start_at_r31=True)
    r89_inputs, r89_base = shape_inputs(model.aperture, terms, family, compact=True)
    learned = tuple(native_edit(model.aperture, model.heads(*inputs, key), terms[3]) for key in model.heads.arms)
    target = model.aperture.aperture(reference / scale)
    relative = (*exact_views(model.aperture, inputs, base, target, anchor, terms[3], learned[-1]),
                *exact_views(model.aperture, r89_inputs, r89_base, target, family[-1], terms[3], learned[-1]))
    native_outputs = (anchor, family[-1], *(anchor + delta for delta in learned), *relative)
    outputs = (raw, reference, *(keep_low_noise(raw, wave * scale, active) for wave in native_outputs))
    waves = tuple(native_aperture(native_numpy(wave)) for wave in outputs)
    norm = np.square(np.abs(waves[1])).mean((1, 2)).clip(1e-12)
    errors = np.stack([np.square(np.abs(wave - waves[1])).mean((1, 2)) / norm for wave in waves], axis=1)
    if len(waves) != len(MODES) or not np.isfinite(errors).all():
        raise ValueError('Incomplete or nonfinite exact W24 aperture counterfactual')
    return np.stack([readout(reader, wave) for wave in waves]), errors


@torch.no_grad()
def predict(rt):
    activate(rt)
    root, source, prior = (Path(rt[key]) for key in ('run_root', 'source_root', 'r31_aperture_root'))
    head, dura, reader, threshold, contract = frozen(rt)
    model = frozen_aperture_complement(dict(rt, run_root=str(prior), r31_aperture_from_r31=True), contract)

    def run(batch):
        raw, exact = (as_iq(np.stack(items)) for items in zip(*batch, strict=True))
        return evaluate(head, dura, reader, threshold, model, raw, exact)

    packet = native(source, 'U_s', contract['counts']['U_s'])[0]
    result, _ = run([components(WAVEFORM_NAMESPACE, VIEWS[-1], (0, SOURCE[0], packet))])
    if result.shape != (len(MODES), 1):
        raise ValueError('Actual source aperture oracle did not produce all readouts')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0))
    print('R31_APERTURE_ORACLE_SMOKE PASS', flush=True)
    rows, rx, ids = panel(source, contract)
    stamp = read(prior / 'source-predictions.json')
    if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
        'PREDICTIONS_FROZEN', ids, list(VIEWS), 0, 0,
    ):
        raise ValueError('R92 frozen source panel differs')
    selected = [stamp['modes'].index(mode) for mode in CONTROLS]
    with np.load(prior / 'predictions.npz', allow_pickle=False) as archive:
        old = {scene: archive[scene][selected] for scene in SCENES}
    data = native(source, 'V', contract['counts']['V'])
    packets = [(int(i), SOURCE[int(j)], data[i]) for i, j in zip(rows, rx, strict=True)]
    guesses, wave_error = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in SCENES:
            stream = pool.map(partial(components, WAVEFORM_NAMESPACE, scene), packets)
            samples = [run([next(stream) for _ in range(min(BATCH, len(rows) - start))])
                       for start in range(0, len(rows), BATCH)]
            modes, errors = zip(*samples, strict=True)
            guesses[scene] = np.concatenate(modes, axis=1)
            if not np.array_equal(guesses[scene][:len(CONTROLS)], old[scene]):
                raise ValueError(f'R92 source predictions changed in {scene}')
            wave_error[scene] = np.concatenate(errors).mean(0).tolist()
            print('R31_APERTURE_ORACLE_PREDICTED', scene, len(rows), flush=True)
    np.savez(root / 'predictions.npz', **guesses)
    write(root / 'waveform.json', dict(metrics=list(MODES), by_scene=wave_error, target_reads=0))
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(MODES), views=list(SCENES), source_truth_reads=0, target_reads=0))


def runtime_config(context, commit):
    rt = span_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_aperture_oracle', run_root=str(runs / RUN),
              release_root=str(releases / f'{RUN}-release'), r31_aperture_root=str(runs / R31_APERTURE_BASE_RUN),
              training_release_root=str(releases / f'{TRAIN_RUN}-release'), allowed_gpus=[7, 1, 6])
    rt['external_releases'].extend(rt[key] for key in ('r31_aperture_root', 'training_release_root'))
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
        score(rt, scenes=SCENES, modes=MODES, reference=PHASE_ANCHOR_MODE)


if __name__ == '__main__':
    main()
