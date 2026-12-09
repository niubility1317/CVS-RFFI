"""Separate decision-sensitive and complementary visible requests on frozen source IQ."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .publish import release, release_commit
from .w24_observation_anchor_run import VIEWS, source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_consensus_fit import FrozenConsensus
from .w24_r31_delta_phase_audit import CONTROLS, frozen_setup, runtime_config as base_runtime, verify_dose
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_direction_metric import starting_state
from .w24_r31_sensitive_oracle import energy, margin_rows, orthonormal_rows, project_rows
from .w24_r31_visible_residual import VISIBLE_NOISE_ARM, VISIBLE_RUNS, visible_lift, visible_rotation, visible_teacher
from .w24_r31_visible_residual_fit import frozen_visible_residual


RUN = '20261209-diagnostic-lora-dura-r31-visible-margin-s2026120773-r01'
LEARNED = 'r208_visible_full'
MODES = (*CONTROLS, LEARNED, 'exact_sensitive_request', 'exact_complementary_request',
         'exact_visible_full', 'exact_general_same_dose')
DIAGNOSTICS = ('active_fraction', 'visible_margin_rank', 'request_gap_energy', 'sensitive_gap_energy',
               'r208_w24_error', 'sensitive_w24_error', 'complementary_w24_error', 'exact_visible_w24_error')


def request_rows(metric, layout, base, ray, native_rows):
    """Pull native classifier derivatives back through the deployed linear inverse."""
    with torch.enable_grad():
        request = torch.zeros_like(layout).requires_grad_(True)
        native = visible_lift(metric, request, base, ray)
        rows = []
        for index, covector in enumerate(native_rows.unbind(dim=1)):
            dot = (covector.conj() * native).real.sum()
            derivative, = torch.autograd.grad(dot, request, retain_graph=index + 1 < native_rows.shape[1])
            rows.append(derivative.flatten(1))
    return orthonormal_rows(torch.stack(rows, dim=1))


@torch.no_grad()
def evaluate(head, dura, reader, threshold, _unused, raw, reference, *, previous, metric, network):
    inputs, scale, nominal, origin, legacy, target, general = frozen_setup(
        head, dura, reader, threshold, raw, reference, previous, metric)
    _, anchor, base, _, _, active = inputs
    start = starting_state(previous.head, inputs, nominal, origin)
    ray = legacy - origin
    learned_request = network(metric, inputs, origin, start)
    exact_request, exact = visible_teacher(metric, inputs, legacy, origin, target)

    def render(request):
        tangent = visible_lift(metric, request, base, ray)
        return visible_rotation(inputs, legacy, origin, tangent)

    learned = render(learned_request)
    gap = (exact_request - learned_request) * active[:, None, None]
    if active.any():
        native_rows = margin_rows(reader, previous.parent.parent.aperture, base + learned, base + exact, reference / scale)
        rows = request_rows(metric, learned_request, base, ray, native_rows) * active[:, None, None]
        sensitive_gap = project_rows(rows, gap.flatten(1)).reshape_as(gap)
        rank = (energy(rows) > .5).sum(1)
    else:
        sensitive_gap = torch.zeros_like(gap)
        rank = torch.zeros_like(active, dtype=torch.long)
    sensitive = render(learned_request + sensitive_gap)
    complementary = render(exact_request - sensitive_gap)
    edits = learned, sensitive, complementary, exact, general
    verify_dose(inputs, origin, legacy, edits)
    points = (anchor, *(base + edit for edit in (nominal, legacy, *edits)))
    predictions, errors = classify_edits(reader, raw, reference, active, scale, points, MODES)
    visible_error = tuple(energy(metric(edit - target).flatten(1)) for edit in edits[:-1])
    diagnostics = torch.stack((active.float(), rank, energy(gap.flatten(1)), energy(sensitive_gap.flatten(1)),
                               *visible_error), dim=-1)
    return predictions, errors, np.asarray(diagnostics.tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = base_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    parent = project / 'runs' / VISIBLE_RUNS[VISIBLE_NOISE_ARM]
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_visible_margin_audit',
              run_root=str(project / 'runs' / RUN), release_root=str(project / 'releases' / f'{RUN}-release'),
              visible_parent=str(parent))
    rt['external_releases'].append(str(parent))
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
        candidate = frozen_visible_residual(dict(rt, run_root=rt['visible_parent'], r31_native_transfer=VISIBLE_NOISE_ARM), contract)
        previous = FrozenConsensus(candidate.parent, candidate.head.prior).eval().requires_grad_(False)
        test = partial(evaluate, previous=previous, metric=candidate.head.metric, network=candidate.head.network)
        predict_frozen(rt, test, SCENES, CONTROLS, MODES, native_evidence=False, label='R31_VISIBLE_MARGIN',
                       control_views=VIEWS, diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=LEARNED)


if __name__ == '__main__':
    main()
