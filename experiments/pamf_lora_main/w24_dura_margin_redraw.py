"""Separate repeatable bias and observation-specific error along the frozen W24 margin."""

import argparse
from concurrent.futures import ThreadPoolExecutor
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
from .w24_dura_margin_audit import RUN as MARGIN_RUN
from .w24_dura_margin_audit import archived_controls, broadcast, dot, input_window, margin_direction, runtime_config
from .w24_factor_audit import panel, trace_components
from .w24_native_full import classify_aperture
from .w24_observation_anchor_run import RECEIVED_PROXY_MARGIN_RUN, bind_redraw_simulator, frozen
from .w24_observation_context_audit import score
from .w24_observation_residual import keep_low_noise, observation_context, offband_power
from .w24_observation_residual_source import BATCH, WAVEFORM_NAMESPACE, as_iq, dispatch
from .w24_received_proxy_margin_fit import ARMS, frozen_proxy


RUN = '20261208-diagnostic-lora-dura-margin-redraw-s2026112559-r01'
SCENES = (VIEWS[-1],)
DRAWS = 12
MODES = ('direct', 'exact_noise', 'r78', 'proxy_margin_waveform', 'proxy_margin_signed',
         'fix_exact_coefficient', 'fix_repeatable_coefficient', 'fix_primary_coefficient',
         'fix_repeatable_sign', 'fix_primary_sign')
MOMENTS = ('exact_coefficient_sq', 'repeatable_coefficient_sq_cross', 'primary_coefficient_sq_cross',
           'repeatable_primary_cross', 'redraw_coefficient_variance', 'exact_sign_match_learned',
           'exact_sign_match_repeatable', 'exact_sign_match_primary')


def split_coefficients(primary, draws):
    """Use independent half means for noise-variance-free squared-moment estimates."""
    first, second = (half.mean(0) for half in draws.chunk(2))
    stable = (first + second) * .5
    innovation = primary - stable
    innovation_first, innovation_second = primary - first, primary - second
    cross = first * innovation_second + second * innovation_first
    return stable, innovation, (first * second, innovation_first * innovation_second, cross)


def simulated(job):
    row, receiver, wave = job
    raw, exact, _, *draws = trace_components(wave, SCENES[0], receiver, row, WAVEFORM_NAMESPACE, redraw=DRAWS)
    return raw, exact, *draws


class Readout:
    def __init__(self, dura, head, reader, threshold, proxy):
        self.dura = dura
        self.head = head
        self.reader = reader
        self.threshold = threshold
        self.proxy = proxy

    def windows(self, raw, *, arms=False):
        scale, observed, *_, predicted = observation_context(self.dura, raw)
        active = offband_power(observed) > self.threshold
        removed = keep_low_noise(torch.zeros_like(observed), self.head(observed, predicted), active)
        features = self.proxy.parent.inputs(observed, observed - removed, removed, predicted)
        waves = (features[1],)
        if arms:
            waves += tuple(self.proxy.arms[name](*features)[1] for name in ARMS)
        return tuple(input_window(keep_low_noise(raw, wave * scale, active)) for wave in waves)

    @torch.no_grad()
    def __call__(self, primary, signal, draws):
        base, waveform, signed = self.windows(primary, arms=True)
        raw, exact = (input_window(value) for value in (primary, signal))
        unit, _, _ = margin_direction(self.reader, base, exact)
        if not torch.isfinite(unit).all() or not unit.abs().any():
            raise ValueError('Invalid frozen W24 margin direction')
        true = dot(exact - base, unit)
        learned = dot(signed - base, unit)
        scores = torch.stack([dot(exact - self.windows(draw)[0], unit) for draw in draws])
        stable, innovation, split = split_coefficients(true, scores)
        orthogonal = signed - broadcast(learned, unit) * unit
        corrected = tuple(orthogonal + broadcast(value, unit) * unit for value in
                          (true, stable, innovation, stable.sign() * true.abs(), innovation.sign() * true.abs()))
        waveforms = (raw, exact, base, waveform, signed, *corrected)
        decisions = np.stack([classify_aperture(self.reader, value) for value in waveforms])
        moments = torch.stack((true.square(), *split, scores.var(0), (true * learned > 0).float(),
                               (true * stable > 0).float(), (true * innovation > 0).float()), dim=-1)
        return decisions, moments


def predict(rt):
    activate(rt)
    root, source, proxy_root = (Path(rt[key]) for key in ('run_root', 'source_root', 'proxy_root'))
    head, dura, reader, threshold, contract = frozen(rt)
    proxy = frozen_proxy(dict(rt, run_root=str(proxy_root)), contract, threshold, head.parent)
    readout = Readout(dura, head, reader, threshold, proxy)
    u = native(source, 'U_s', contract['counts']['U_s'])[0]
    raw, exact, _ = trace_components(u, SCENES[0], SOURCE[0], 0, WAVEFORM_NAMESPACE)
    bind_redraw_simulator(rt['release_root'])
    smoke = simulated((0, SOURCE[0], u))
    if not np.array_equal(raw, smoke[0]) or not np.array_equal(exact, smoke[1]) or any(
            np.array_equal(raw, draw) for draw in smoke[2:]):
        raise ValueError('Fixed channel noise redraw must reproduce both primary and exact IQ')
    predictions, moments = readout(*(as_iq(wave[None]) for wave in smoke[:2]),
                                  tuple(as_iq(wave[None]) for wave in smoke[2:]))
    if predictions.shape != (len(MODES), 1) or not moments.isfinite().all():
        raise ValueError('Real source redraw must yield finite moments and every prediction')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', fixed_channel=True, target_reads=0))
    print('OBSERVATION_MARGIN_REDRAW_SMOKE PASS', flush=True)

    rows, rx, ids = panel(source, contract)
    scene = SCENES[0]
    margin = archived_controls(Path(rt['margin_root']), ids, MODES[:3])
    proxy_modes = archived_controls(proxy_root, ids, MODES[3:5])
    data = native(source, 'V', contract['counts']['V'])
    jobs = [(int(i), SOURCE[int(r)], data[i]) for i, r in zip(rows, rx, strict=True)]
    readouts, metrics = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        stream = pool.map(simulated, jobs)
        for start in range(0, len(jobs), BATCH):
            columns = zip(*(next(stream) for _ in range(min(BATCH, len(jobs) - start))), strict=True)
            raw, exact, *draws = (as_iq(np.stack(waves)) for waves in columns)
            decisions, moments = readout(raw, exact, draws)
            readouts.append(decisions)
            metrics.extend(moments.tolist())
    predictions = np.concatenate(readouts, axis=1)
    controls = np.concatenate((margin[scene][:3], proxy_modes[scene]))
    if not np.array_equal(predictions[:len(controls)], controls):
        raise ValueError('Source redraw did not reproduce the original five frozen decisions')
    values = np.asarray(metrics, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite W24 redraw coefficients')
    np.savez(root / 'predictions.npz', **{scene: predictions})
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids, modes=list(MODES),
          views=list(SCENES), source_truth_reads=0, target_reads=0, redraws=DRAWS))
    write(root / 'waveform.json', dict(draws=DRAWS, target_reads=0,
          means=dict(zip(MOMENTS, values.mean(0).tolist(), strict=True))))
    print('OBSERVATION_MARGIN_REDRAW_PREDICTED', scene, len(jobs), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('publish', 'dispatch', 'predict-audit', 'score-audit'))
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ssh-config', type=Path)
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.phase == 'publish':
        rt = runtime_config(rt, release_commit(Path.cwd()))
        runs = PurePosixPath(rt['run_root']).parent
        releases = PurePosixPath(rt['release_root']).parent
        rt.update(run_id=RUN, runner=__spec__.name, run_root=f'{runs}/{RUN}',
                  release_root=f'{releases}/{RUN}-release',
                  proxy_root=f'{runs}/{RECEIVED_PROXY_MARGIN_RUN}', margin_root=f'{runs}/{MARGIN_RUN}')
        rt['external_releases'].extend((rt['proxy_root'], rt['margin_root']))
        release(Path.cwd(), args.output, rt, args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=__spec__.name, worker_file=__file__,
                 phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        predict(rt)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference='proxy_margin_signed')


if __name__ == '__main__':
    main()
