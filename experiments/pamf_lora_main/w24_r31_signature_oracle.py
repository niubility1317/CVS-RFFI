"""Compare deterministic source IQ fingerprint directions at the same LoRa dose."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .publish import release, release_commit
from .w24_observation_anchor_run import source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual import CHIRP_POINTS, nominal_chirp
from .w24_observation_residual_source import dispatch
from .w24_r31_center_null_oracle import CONTROLS
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_native_transfer_fit import frozen_transfer
from .w24_r31_sensitive_oracle import (
    ARM, DIAGNOSTICS, MODES, evaluate, integrated_rows, runtime_config as sensitivity_runtime,
)
from .w24_r31_structure import structure_error
from .w24_r31_wavelet import carrier_frame


RUN = '20261209-diagnostic-lora-dura-r31-fixed-dose-physical-signature-s2026120773-r01'
BLOCK = 128


def mirror_profile(wave, frame):
    """Measure centered complex second moments in a common dechirped frame."""
    aligned = wave.unflatten(-1, (-1, CHIRP_POINTS)) * frame.conj()
    blocks = aligned.unflatten(-1, (-1, BLOCK))
    residual = blocks - blocks.mean(dim=-1, keepdim=True)
    power = blocks.abs().square().mean(dim=-1).clamp_min(1e-6)
    return residual.square().mean(dim=-1) / power


def signature_rows(_reader, aperture, base, feasible, reference):
    """Obtain three physical objective derivatives without a trained classifier."""
    with torch.no_grad():
        frame, _ = carrier_frame(base, base, nominal_chirp().to(base.device))
        source = aperture.aperture(reference)
        image = mirror_profile(reference, frame)

    def components(points):
        visible = aperture.aperture(points)
        compared = source.repeat(3, 1, 1)
        phase = structure_error(visible, compared, 'phase')
        envelope = structure_error(visible, compared, 'envelope')
        mirror_error = mirror_profile(points, frame.repeat(3, 1, 1)) - image.repeat(3, 1, 1)
        mirror = mirror_error.abs().square().mean(dim=(-2, -1))
        return torch.stack((phase, envelope, mirror), dim=-1)

    return integrated_rows(base, feasible, components)


def runtime_config(context, commit):
    rt = sensitivity_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_signature_oracle', run_root=str(project / 'runs' / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[2])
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
        contract = source_contract(Path(rt['source_root']))
        fixed = frozen_transfer(dict(rt, run_root=rt['fixed_checkpoint'], r31_native_transfer=ARM), contract).head
        predict_frozen(rt, partial(evaluate, fixed=fixed, build_rows=signature_rows), SCENES, CONTROLS, MODES,
                       native_evidence=False, label='R31_SIGNATURE_ORACLE', diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference='fixed_direction')


if __name__ == '__main__':
    main()
