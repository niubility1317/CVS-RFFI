"""Locate R188's projection losses using only the frozen LoRa source panel."""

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
from .w24_observation_anchor_run import PHASE_ANCHOR_MODE, R31_TRANSFER_RUNS, VIEWS, source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual import chirp_shape
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_aperture_writeback import frozen_writeback, readouts
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_dose_frontier_oracle import runtime_config as base_runtime
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_joint_moments import CROSSED_ARM, MOMENT_MODES
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_residual_split_fit import r31_terms


RUN = '20261209-diagnostic-lora-dura-r31-aperture-writeback-s2026120773-r01'
FIRST_MATCHED = f'r31_{CROSSED_ARM}_first_matched'
CONTROLS = ('direct', 'exact_noise', PHASE_ANCHOR_MODE, *(f'r31_{CROSSED_ARM}_{mode}' for mode in MOMENT_MODES))
MODES = (*CONTROLS, 'raw_stage_one', 'gain_protected_stage_one', 'capped_stage_one',
         'aperture_matched', 'aperture_native', 'exact_legacy_matched', 'exact_aperture_matched',
         'exact_legacy_native', 'exact_aperture_native')
DIAGNOSTICS = ('active_fraction', 'nominal_increment_rms', 'raw_increment_rms', 'gain_protected_increment_rms',
               'capped_increment_rms', 'matched_writeback_objective', 'matched_legacy_objective',
               'native_writeback_objective', 'native_legacy_objective')


def verify(inputs, nominal, origin, pairs):
    _, _, base, old, radius, active = inputs
    expected = (nominal - origin).norm(dim=-1)
    for matched, native in pairs:
        for state in (matched, native):
            if (not state.isfinite().all() or torch.count_nonzero(state[~active])
                    or ((old + state).norm(dim=-1)[active] > radius[active] + 2e-5).any()):
                raise ValueError('W24 projection violates the native budget or Clean bypass')
            torch.testing.assert_close(chirp_shape(state, base), state, atol=2e-6, rtol=1e-4)
        torch.testing.assert_close((matched - origin).norm(dim=-1), expected, atol=2e-5, rtol=5e-4)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, _archived_parent, raw, reference, *, writer):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    parent = writer.previous.parent
    base = parent.parent(*terms)[-2]
    old, radius = native_budget(base, anchor, removed)
    inputs = observed, anchor, base, old, radius, active
    baseline = parent.head.details(*inputs)
    nominal, origin = baseline.edit, baseline.origin
    result = writer.previous.head(inputs, nominal, origin)
    outputs, desired, first_native = readouts(writer.metric, inputs, nominal, origin, result)
    gain_protected = chirp_shape(desired, base)
    exact = reference / scale - base
    exact_legacy_matched = redirect_edit(exact - origin, origin, nominal, base, old, radius, active)
    exact_legacy_native = realize_edit(exact, base, old, radius, active)
    exact_matched = writer.metric.project(exact, exact_legacy_matched, inputs, nominal, origin, matched=True)
    exact_native = writer.metric.project(exact, exact_legacy_native, inputs, nominal, origin, matched=False)
    verify(inputs, nominal, origin, (outputs[2:], (exact_matched, exact_native)))

    points = (anchor, *(base + edit for edit in (*result[0], desired, gain_protected, first_native,
                                               *outputs[2:], exact_legacy_matched, exact_matched,
                                               exact_legacy_native, exact_native)))
    guesses, errors = classify_edits(reader, raw, reference, active, scale, points, MODES)
    incremental = tuple((edit - origin).abs().square().mean(-1).sqrt()
                        for edit in (nominal, desired, gain_protected, first_native))
    cost = tuple(writer.metric.objective(edit, desired) for edit in (outputs[2], result[0][1],
                                                                   outputs[3], first_native))
    values = torch.stack((active.float(), *incremental, *cost), dim=-1)
    return guesses, errors, np.asarray(values.tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = base_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    parent = str(project / 'runs' / R31_TRANSFER_RUNS[CROSSED_ARM])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_aperture_writeback_audit',
              run_root=str(project / 'runs' / RUN), release_root=str(project / 'releases' / f'{RUN}-release'),
              allowed_gpus=[2], source_controls_root=parent, writeback_parent=parent,
              consensus_parent=str(project / 'runs' / R31_TRANSFER_RUNS['native_spectral_bias_redraw']))
    rt['external_releases'].extend((parent, rt['consensus_parent']))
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
        contract = source_contract(Path(rt['source_root']))
        writer = frozen_writeback(rt, contract)
        predict_frozen(rt, partial(evaluate, writer=writer), SCENES, CONTROLS, MODES, native_evidence=False,
                       label='R31_APERTURE_WRITEBACK', control_views=VIEWS, diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=FIRST_MATCHED)


if __name__ == '__main__':
    main()
