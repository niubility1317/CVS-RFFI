"""Source-only, equal-dose tests of two local structure directions in W24."""

import argparse
from pathlib import Path, PurePosixPath

import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .publish import release, release_commit
from .w24_observation_context_audit import score
from .w24_observation_residual import chirp_shape
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm, scale_packet
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_center_null_oracle import CONTROLS, REFERENCE, runtime_config as edge_runtime
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_structure import structure_error


RUN = '20261208-diagnostic-lora-dura-r31-native-local-structure-s2026120773-r01'
MODES = (*CONTROLS, 'matched_waveform_direction', 'matched_phase_direction', 'matched_envelope_direction',
         'matched_feasible_direction', 'feasible_full')


def local_directions(aperture, base, feasible):
    reference = aperture.aperture(feasible)
    with torch.enable_grad():
        native = base.detach().requires_grad_()
        estimate = aperture.aperture(native)
        waveform = (estimate - reference).abs().square().mean(dim=(-2, -1))
        risks = (waveform, structure_error(estimate, reference, 'phase'), structure_error(estimate, reference, 'envelope'))
        derivatives = tuple(torch.autograd.grad(risk.sum(), native, retain_graph=index < len(risks) - 1)[0]
                            for index, risk in enumerate(risks))
    return tuple(chirp_shape(-delta, base) for delta in derivatives)


def match_dose(edits):
    doses = tuple(packet_norm(edit) for edit in edits)
    common = torch.stack(doses).amin(0)
    return tuple(scale_packet(edit, common / dose.clamp_min(1e-12)) for edit, dose in zip(edits, doses, strict=True))


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference):
    terms, scale = r31_terms(dura, head, threshold, raw)
    _, _, anchor, removed, active = terms
    outputs = parent(*terms)
    base = outputs[-2]
    old, radius = native_budget(base, anchor, removed)
    teacher = realize_edit(reference / scale - base, base, old, radius, active)
    directions = local_directions(parent.aperture, base, base + teacher)
    dose = packet_norm(teacher)
    errors = tuple(realize_edit(scale_packet(direction, dose / packet_norm(direction).clamp_min(1e-12)),
                                base, old, radius, active) for direction in directions)
    matched = match_dose((*errors, teacher))
    excess = torch.stack(tuple(packet_norm(base + edit - anchor) - .5 * packet_norm(removed)
                               for edit in (*matched, teacher)))
    if not excess.isfinite().all() or (excess > 2e-5).any():
        raise ValueError('Structural direction diagnostic violated the shared native budget')
    points = (anchor, *outputs[-3:], *(base + edit for edit in (*matched, teacher)))
    return classify_edits(reader, raw, reference, active, scale, points, MODES)


def runtime_config(context, commit):
    rt = edge_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_structure_oracle', run_root=str(project / 'runs' / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[4, 7, 0])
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
        predict_frozen(rt, evaluate, SCENES, CONTROLS, MODES, native_evidence=False, label='R31_STRUCTURE_ORACLE')
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=REFERENCE)


if __name__ == '__main__':
    main()
