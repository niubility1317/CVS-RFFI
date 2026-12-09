"""Measure local RF direction coverage independently of target decisions."""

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
from .w24_observation_residual import chirp_shape
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_aperture_writeback import ApertureMetric
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_direction_metric import starting_state
from .w24_r31_direction_metric_audit import BASELINE, CONTROLS, runtime_config as prior_runtime
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_local_signature import exchange_space, frozen_local_signature, readout, signature_space
from .w24_r31_native_transfer import native_budget
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_sensitive_oracle import energy, margin_rows, orthonormal_rows


RUN = '20261209-diagnostic-lora-dura-r31-local-signature-s2026120773-r01'
MODES = (*CONTROLS, 'learned_structure', 'learned_complement', 'exact_aperture',
         'exact_local_linear', 'exact_local_delayed', 'exact_delayed_complement')
DIAGNOSTICS = ('active_fraction', 'remaining_exact_energy', 'sensitive_trace',
               *(f'{kind}_{field}' for kind in ('linear', 'delayed')
                 for field in ('rank', 'remaining_exact_energy', 'sensitive_trace')))


def verify(space, values, donors, inputs, origin, nominal):
    _, _, base, old, radius, active = inputs
    expected = (nominal - origin).norm(dim=-1)
    for edit, source in zip(values, donors, strict=True):
        if not edit.isfinite().all() or ((old + edit).norm(dim=-1)[active] > radius[active] + 4e-5).any():
            raise ValueError('Local signature exchange violated the native budget')
        torch.testing.assert_close(chirp_shape(edit, base), edit, atol=3e-6, rtol=2e-4)
        torch.testing.assert_close((edit - origin).norm(dim=-1), expected, atol=4e-5, rtol=5e-4)
        torch.testing.assert_close(space.project(edit - source), torch.zeros_like(edit), atol=4e-6, rtol=0.)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, _parent, raw, reference, *, wave, metric):
    if reader.training or any(param.requires_grad for param in reader.parameters()):
        raise ValueError('Source coverage measurement requires the frozen W24 reader')
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    base = wave.parent.parent(*terms)[-2]
    old, radius = native_budget(base, anchor, removed)
    inputs = observed, anchor, base, old, radius, active
    parent = wave.parent.head.details(*inputs)
    nominal, origin = parent.edit, parent.origin
    start = starting_state(wave.head.prior, inputs, nominal, origin)
    control = wave.head.refinement(inputs, nominal, origin, start)
    legacy, learned = control[1:3]
    target = reference / scale - base
    pure = redirect_edit(target - origin, origin, nominal, base, old, radius, active)
    exact = metric.project(target, pure, inputs, nominal, origin, matched=True)

    spaces = tuple(signature_space(base + legacy, start.carrier, base, delayed=delayed) for delayed in (False, True))
    mixed = readout(spaces[1], legacy, learned, inputs, origin)
    center = old + origin
    inside, outside = exact - origin, legacy - origin
    exact_projection = tuple(origin + exchange_space(space, inside, outside, center, radius) for space in spaces)
    exact_complement = origin + exchange_space(spaces[1], outside, inside, center, radius)
    verify(spaces[0], exact_projection[:1], (exact,), inputs, origin, nominal)
    verify(spaces[1], (*mixed, exact_projection[1], exact_complement), (learned, legacy, exact, legacy),
           inputs, origin, nominal)

    if active.any():
        gradients = margin_rows(reader, wave.parent.parent.aperture, base + legacy, base + exact, reference / scale)
        sensitive = orthonormal_rows(chirp_shape(gradients, base[:, None].expand_as(gradients))) * active[:, None, None]
    else:
        sensitive = torch.zeros_like(base[:, None].expand(-1, 3, -1))
    remaining = exact - legacy
    fields = [active.float(), energy(remaining), energy(sensitive).sum(1)]
    for space in spaces:
        trace = sum(energy(space.project(way)) for way in sensitive.unbind(1))
        fields.extend((space.rank(), energy(space.project(remaining)), trace))
    points = (anchor, *(base + edit for edit in (*control, *mixed, exact, *exact_projection, exact_complement)))
    decision, errors = classify_edits(reader, raw, reference, active, scale, points, MODES)
    return decision, errors, np.asarray(torch.stack(fields, dim=-1).tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = prior_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_local_signature_audit',
              run_root=str(project / 'runs' / RUN), release_root=str(project / 'releases' / f'{RUN}-release'),
              allowed_gpus=[2])
    rt['external_releases'].remove(rt.pop('repeat_root'))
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
        wave = frozen_local_signature(rt, contract).wave
        metric = ApertureMetric(wave.parent.parent.aperture)
        predict_frozen(rt, partial(evaluate, wave=wave, metric=metric), SCENES, CONTROLS, MODES,
                       native_evidence=False, label='R31_LOCAL_SIGNATURE', control_views=VIEWS,
                       diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=BASELINE)


if __name__ == '__main__':
    main()
