"""Attribute frozen joint LoRa fusion using simulator information on source V."""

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
from .w24_observation_anchor_run import DEVICE, R31_PAIRED_PRIVATE_RUN, R31_TRANSFER_RUNS, SEED, source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual import CHIRP_POINTS
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_center_null_oracle import CONTROLS, REFERENCE, runtime_config as edge_runtime
from .w24_r31_direction_dose_fit import FIT_FILE
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_joint import BAND_WIDTHS, JOINT_OBJECTIVE, NativeJointRestoration, band_power, coefficient_tiles, signal_tiles
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_residual_split_fit import r31_terms


RUN = '20261209-diagnostic-lora-dura-r31-joint-fusion-oracle-s2026120773-r01'
ARM = 'native_joint_precision'
MODES = (*CONTROLS, 'joint_calibrated', 'joint_prior_only', 'joint_exact_variance',
         'joint_exact_covariance', 'joint_exact_full')


def oracle_weights(prior_error, measurement_error):
    # One coefficient-homogeneous weight per band and physical packet.
    prior = band_power(prior_error).mean(dim=(1, 2))
    observed = band_power(measurement_error).mean(dim=(1, 2))
    cross = torch.stack(tuple(
        (p.conj() * y).real.mean(dim=(1, 2, 3))
        for p, y in zip(prior_error.split(BAND_WIDTHS, dim=-1),
                        measurement_error.split(BAND_WIDTHS, dim=-1), strict=True)
    ), dim=-1)
    innovation_power = band_power(measurement_error - prior_error).mean(dim=(1, 2))
    marginal = prior / (prior + observed).clamp_min(1e-10)
    corrected = (prior - cross) / innovation_power.clamp_min(1e-10)
    corrected = torch.where(innovation_power > 1e-10, corrected, 0.)
    return marginal, corrected.clamp(0., 1.)


def mix_bands(prior, observed, weights):
    return torch.cat(tuple(
        p + w[:, None, None, None] * (y - p)
        for p, y, w in zip(prior.split(BAND_WIDTHS, dim=-1), observed.split(BAND_WIDTHS, dim=-1),
                           weights.unbind(-1), strict=True)
    ), dim=-1)


def frozen_joint(root, contract):
    if root.name != R31_TRANSFER_RUNS[ARM]:
        raise ValueError('Unexpected joint checkpoint source')
    fit, smoke = (read(root / filename) for filename in ('fit.json', 'smoke.json'))
    expected = dict(status='SOURCE_FROZEN', source_role='U_s', source_contract=contract['protocol'],
                    parent=R31_PAIRED_PRIVATE_RUN, transfer_arm=ARM, objective=JOINT_OBJECTIVE, seed=SEED,
                    joint_precision=True, steps=10240, physical_packets=13440, views_per_packet=2,
                    F_reads=0, TX_reads=0, V_reads=0, target_reads=0)
    if (any(fit.get(key) != value for key, value in expected.items()) or smoke['status'] != 'PASS'
            or smoke['joint_precision_probe'] is not True):
        raise ValueError('Invalid source-frozen joint checkpoint')
    joint = NativeJointRestoration(calibrated=True).to(DEVICE)
    joint.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return joint.eval().requires_grad_(False)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference, *, joint):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    controls = parent(*terms)
    base = controls[-2]
    old, radius = native_budget(base, anchor, removed)
    result = joint.details(observed, anchor, base, old, radius, active)
    target = reference / scale - base
    exact = coefficient_tiles(target.unflatten(-1, (-1, CHIRP_POINTS)) * result.frame.conj() / result.sigma)
    marginal, corrected = oracle_weights(result.prior - exact, result.observed - exact)
    coefficients = (result.prior, mix_bands(result.prior, result.observed, marginal),
                    mix_bands(result.prior, result.observed, corrected))
    proposals = tuple((signal_tiles(coeff) * result.frame * result.sigma).flatten(-2) for coeff in coefficients)
    edits = (result.edit, *(realize_edit(proposal, base, old, radius, active) for proposal in (*proposals, target)))
    excess = torch.stack(tuple(packet_norm(base + edit - anchor) - .5 * packet_norm(removed) for edit in edits))
    if not excess.isfinite().all() or (excess > 2e-5).any():
        raise ValueError('Joint fusion diagnostic broke the shared native budget')
    points = (anchor, *controls[-3:], *(base + edit for edit in edits))
    return classify_edits(reader, raw, reference, active, scale, points, MODES)


def runtime_config(context, commit):
    rt = edge_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_joint_oracle', run_root=str(project / 'runs' / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[1, 7], gpu_min_free_mib=6144,
              joint_checkpoint=str(project / 'runs' / R31_TRANSFER_RUNS[ARM]))
    rt['external_releases'].append(rt['joint_checkpoint'])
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
        evaluator = partial(evaluate, joint=frozen_joint(Path(rt['joint_checkpoint']), contract))
        predict_frozen(rt, evaluator, SCENES, CONTROLS, MODES, native_evidence=False, label='R31_JOINT_FUSION_ORACLE')
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=REFERENCE)


if __name__ == '__main__':
    main()
