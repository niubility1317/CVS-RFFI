"""Audit source-only packet-neighborhood directions at a fixed native LoRa dose."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from torch.nn import functional as F

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .data import SOURCE
from .full_packet_views import source_role
from .publish import release, release_commit
from .w24_observation_anchor_run import source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual import CHIRP_POINTS, nominal_chirp
from .w24_observation_residual_source import as_iq, dispatch
from .w24_r31_center_null_oracle import CONTROLS
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_native_transfer_fit import frozen_transfer
from .w24_r31_sensitive_oracle import (
    ARM, DIAGNOSTICS, MODES, RIVALS, evaluate, integrated_rows, runtime_config as sensitivity_runtime,
)
from .w24_r31_wavelet import carrier_frame


RUN = '20261209-diagnostic-lora-dura-r31-fixed-dose-source-neighbors-s2026120773-r01'
PER_RECEIVER = 128
BANK_SEED = 2026120921
NEAR = 96


def packet_spectrum(wave, frame):
    """Describe signed near-carrier IQ and resolved in-band and full-band power."""
    current = wave.unflatten(-1, (-1, CHIRP_POINTS)) * frame.conj()
    scale = current.abs().square().mean(-1, keepdim=True).clamp_min(1e-10).sqrt()
    current = current / scale
    spectrum = torch.fft.fftshift(torch.fft.fft(current, norm='ortho'), dim=-1)
    dc = CHIRP_POINTS // 2
    near = torch.cat((spectrum[..., dc - NEAR:dc], spectrum[..., dc + 1:dc + 1 + NEAR]), dim=-1)
    mean = near.mean(dim=-2)
    broad = spectrum.abs().square().unflatten(-1, (-1, 16)).mean(-1).log1p()
    temporal = current.abs().square().unflatten(-1, (-1, 32)).mean(-1).log1p()
    variation = near.abs().square().mean(dim=-2).log1p()
    return torch.cat((mean.real.asinh(), mean.imag.asinh(), variation, broad.mean(-2), temporal.mean(-2)), dim=-1)


class SourceNeighbors:
    """A frozen source-U packet bank with between-receiver mean differences removed."""

    def __init__(self, by_receiver):
        means = by_receiver.mean(dim=1)
        self.center = means.mean(dim=0)
        variability = (by_receiver - means[:, None]).square().mean(dim=(0, 1)).sqrt()
        self.scale = variability.clamp_min((.1 * variability.median()).clamp_min(1e-5))
        between = (means - self.center) / self.scale
        _, strengths, axes = torch.linalg.svd(between.double(), full_matrices=False)
        use = strengths > strengths.amax().clamp_min(1e-12) * 1e-6
        self.axes = axes[use].to(by_receiver.dtype)
        self.bank = self.embed(by_receiver.flatten(0, 1))
        self.chirp = nominal_chirp().to(by_receiver.device)

    def remove_receiver(self, features):
        whitened = (features - self.center) / self.scale
        return whitened - (whitened @ self.axes.T) @ self.axes

    def embed(self, features):
        return F.normalize(self.remove_receiver(features), dim=-1, eps=1e-8)

    def rows(self, _reader, _aperture, base, feasible, reference):
        with torch.no_grad():
            frame, _ = carrier_frame(base, base, self.chirp)
            truth = self.embed(packet_spectrum(reference, frame))
            rivals = (truth @ self.bank.T).topk(RIVALS, dim=1).indices
            contrast = truth[:, None] - self.bank[rivals]

        def components(points):
            features = self.embed(packet_spectrum(points, frame.repeat(3, 1, 1)))
            return (features[:, None] * contrast.repeat(3, 1, 1)).sum(dim=-1)

        return integrated_rows(base, feasible, components)


@torch.no_grad()
def source_neighbors(source, contract):
    raw, receivers, _, _ = source_role(source, contract, 'U_s')
    rng = np.random.default_rng(BANK_SEED)
    groups = []
    for name in SOURCE:
        pool = np.flatnonzero(receivers == name)
        rows = np.sort(rng.choice(pool, PER_RECEIVER, replace=False))
        values = []
        for group in rows.reshape(-1, 16):
            wave = as_iq(raw[group])
            frame, _ = carrier_frame(wave, wave, nominal_chirp().to(wave.device))
            values.append(packet_spectrum(wave, frame))
        groups.append(torch.cat(values))
    bank = SourceNeighbors(torch.stack(groups))
    if not bank.bank.isfinite().all() or not bank.bank.abs().any():
        raise ValueError('Source neighborhood has no finite packet evidence')
    return bank


def runtime_config(context, commit):
    rt = sensitivity_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_neighbor_oracle', run_root=str(project / 'runs' / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[4])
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
        dispatch(args.runtime, rt, worker_module=rt['runner'], worker_file=__file__, phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        source = Path(rt['source_root'])
        contract = source_contract(source)
        fixed = frozen_transfer(dict(rt, run_root=rt['fixed_checkpoint'], r31_native_transfer=ARM), contract).head
        bank = source_neighbors(source, contract)
        predict_frozen(rt, partial(evaluate, fixed=fixed, build_rows=bank.rows), SCENES, CONTROLS, MODES,
                       native_evidence=False, label='R31_NEIGHBOR_ORACLE', diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference='fixed_direction')


if __name__ == '__main__':
    main()
