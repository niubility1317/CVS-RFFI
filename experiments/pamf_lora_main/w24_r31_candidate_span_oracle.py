"""Source-only test of the correction directions exposed by frozen LoRa restorers."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .publish import release, release_commit
from .w24_observation_anchor_run import PHASE_ANCHOR_MODE, R31_TRANSFER_RUNS, source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual import CHIRP_POINTS, chirp_shape
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_blind_prior_fit import frozen_blind_prior
from .w24_r31_consensus_fit import frozen_consensus
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_dose_frontier_oracle import LEARNED, runtime_config as frontier_runtime
from .w24_r31_fixed_dose import COLLINEAR, EPS, inner_real, redirect_edit, redirect_increment, unit_or
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_native_transfer_fit import frozen_transfer
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_sensitive_oracle import energy, margin_rows, orthonormal_rows, project_rows


RUN = '20261209-diagnostic-lora-dura-r31-candidate-span-s2026120773-r01'
NOMINAL = f'r31_{LEARNED}_transfer'
CONTROLS = ('direct', 'exact_noise', PHASE_ANCHOR_MODE, NOMINAL)
ARMS = ('native_consensus_alternating', 'native_consensus_dual', 'native_blind_same_chirp', 'native_blind_cross_chirp')
SPAN_MODES = ('packet_wave', 'chirp_wave', 'packet_sensitive', 'chirp_sensitive')
MODES = (*CONTROLS, 'r180_native', 'r181_native', 'r182_native', 'r183_native',
         'equal_mix', *SPAN_MODES, 'full_exact_direction')
DIAGNOSTICS = ('active_fraction', 'packet_rank', 'chirp_rank', 'exact_energy',
               'packet_exact_energy', 'chirp_exact_energy', 'sensitive_rank',
               'packet_sensitive_rank_trace', 'chirp_sensitive_rank_trace')


class DirectionSpan(NamedTuple):
    basis: torch.Tensor

    def ranks(self):
        return (self.basis.abs().square().sum(-1) > .5).sum(dim=(-1, -2))

    def project(self, wave):
        blocks, length = self.basis.shape[1], self.basis.shape[-1]
        flat_basis = self.basis.flatten(0, 1)
        values = wave.unflatten(-1, (blocks, length)).flatten(0, 1)
        return project_rows(flat_basis, values).unflatten(0, wave.shape[:-1] + (blocks,)).flatten(-2)

    def tangent(self, axis):
        blocks, size, length = self.basis.shape[1:]
        shaped = axis.unflatten(-1, (blocks, length))
        radial = (self.basis.conj() * shaped.unsqueeze(2)).real.sum(-1)
        available = energy(self.basis) - radial.square()
        choice = available.flatten(1).argmax(-1)
        row = self.basis.flatten(1, 2).gather(
            1, choice[:, None, None].expand(-1, 1, length)).squeeze(1)
        placed = row[:, None] * (choice[:, None] // size == torch.arange(blocks, device=axis.device))[..., None]
        unit = placed.flatten(-2)
        return unit_or(unit - inner_real(unit, axis) * axis, torch.zeros_like(axis), minimum=COLLINEAR)


def build_span(nominal, candidates, *, by_chirp):
    """Retain the actual base direction and orthogonalize the candidate changes."""
    length = CHIRP_POINTS if by_chirp else nominal.shape[-1]
    basis_start = nominal.unflatten(-1, (-1, length))
    proposals = torch.stack(tuple(value - nominal for value in candidates), dim=1)
    proposals = proposals.unflatten(-1, (-1, length)).transpose(1, 2)
    if by_chirp:
        proposals = torch.cat((proposals, 1j * proposals, 1j * basis_start.unsqueeze(2)), dim=2)
    first = unit_or(basis_start, torch.zeros_like(basis_start)).unsqueeze(2)
    remainder = proposals - first * (proposals * first.conj()).real.sum(-1, keepdim=True)
    scaled = unit_or(remainder, torch.zeros_like(remainder), minimum=1e-6)
    other = orthonormal_rows(scaled.flatten(0, 1)).unflatten(0, basis_start.shape[:2])
    return DirectionSpan(torch.cat((first, other), dim=2))


def fit_span(span, desired, nominal, center, radius):
    """Use the best alignment within the span and the same native dose/cap."""
    inside = span.project(center)
    outside = (center - inside).norm(dim=-1)
    local_radius = (radius.square() - outside.square()).clamp_min(0.).sqrt()
    proposal = span.project(desired)
    edit = redirect_increment(proposal, nominal, inside, local_radius)
    dose = nominal.norm(dim=-1, keepdim=True)
    distance = inside.norm(dim=-1, keepdim=True)
    axis = inside / distance.clamp_min(EPS)
    direction = unit_or(proposal, nominal / dose.clamp_min(EPS))
    radial = inner_real(direction, axis)
    used = inner_real(nominal / dose.clamp_min(EPS), axis)
    limit = (local_radius[:, None].square() - distance.square() - dose.square())
    limit = (limit / (2. * distance * dose).clamp_min(EPS ** 2)).clamp(-1., 1.)
    fallback = span.tangent(axis)
    collinear = ((direction - radial * axis).norm(dim=-1, keepdim=True) <= COLLINEAR)
    existing_collinear = ((nominal / dose.clamp_min(EPS) - used * axis).norm(dim=-1, keepdim=True) <= COLLINEAR)
    use_fallback = ((distance > EPS) & (dose > EPS) & (radial > limit) & collinear & existing_collinear
                    & (fallback.norm(dim=-1, keepdim=True) > EPS))
    tangent_length = (1. - limit.square()).clamp_min(0.).sqrt()
    boundary = limit.to(axis.real.dtype) * axis + tangent_length.to(axis.real.dtype) * fallback
    return torch.where(use_fallback, dose * boundary, edit)


def sensitive_priority(reference, nominal, directions):
    wanted = project_rows(directions, reference - nominal)
    dose = nominal.norm(dim=-1, keepdim=True)
    return nominal + dose * unit_or(wanted, torch.zeros_like(wanted), minimum=1e-7)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference, *, baseline, alternatives, extended=None):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    base = parent(*terms)[-2]
    old, radius = native_budget(base, anchor, removed)
    args = observed, anchor, base, old, radius, active
    trained = baseline.details(*args)
    nominal, origin = trained.edit, trained.origin
    exact = realize_edit(reference / scale - base, base, old, radius, active)
    root = nominal - origin
    ideal = exact - origin
    upper = redirect_edit(ideal, origin, nominal, base, old, radius, active)

    outputs = []
    for model, index in alternatives:
        rendered = model(args, nominal, origin)[0]
        torch.testing.assert_close(rendered[0], nominal, rtol=0., atol=0.)
        outputs.append(rendered[index])
    candidates = tuple(edit - origin for edit in outputs)
    spaces = tuple(build_span(root, candidates, by_chirp=local) for local in (False, True))
    center = old + origin
    mean_direction = torch.stack((root, *candidates)).mean(0)
    mixed = fit_span(spaces[0], mean_direction, root, center, radius)

    if active.any():
        gradient = margin_rows(reader, parent.aperture, base + nominal, base + upper, reference / scale)
        gradient = chirp_shape(gradient, base[:, None].expand_as(gradient))
        directions = orthonormal_rows(gradient) * active[:, None, None]
    else:
        directions = torch.zeros_like(base[:, None]).expand(-1, 3, -1)
    sensitive = sensitive_priority(upper - origin, root, directions)
    state = tuple(fit_span(space, desired, root, center, radius)
                  for desired in (ideal, sensitive) for space in spaces)
    for edit in (mixed, *state):
        cap_violation = ((center + edit).norm(dim=-1) - radius > 3e-5) & active
        if (not edit.isfinite().all() or (edit.norm(dim=-1) - root.norm(dim=-1)).abs().max() > 3e-5
                or cap_violation.any() or torch.count_nonzero(edit[~active])):
            raise ValueError('A candidate-span readout broke the matched dose or the native budget')
    for space, estimate in zip(spaces * 2, state, strict=True):
        if (estimate - space.project(estimate)).norm(dim=-1).max() > 4e-5:
            raise ValueError('A candidate-span readout left its registered span')
    points = (anchor, base + nominal, *(base + edit for edit in outputs),
              *(base + origin + value for value in (mixed, *state)), base + upper)
    modes = MODES
    trace = tuple(sum(energy(space.project(way)) for way in directions.unbind(1)) for space in spaces)
    values = torch.stack((active.float(), *(space.ranks() for space in spaces), energy(ideal),
                          *(energy(space.project(ideal)) for space in spaces),
                          energy(directions).sum(1), *trace), dim=-1)
    if extended is not None:
        extra, names, diagnostics = extended(spaces[1], parent.aperture.aperture, base + origin,
                                             reference / scale, state[1], root, center, radius, active)
        points = (*points, *(base + origin + item for item in extra))
        modes = (*modes, *names)
        values = torch.cat((values, diagnostics), dim=-1)
    decisions, errors = classify_edits(reader, raw, reference, active, scale, points, modes)
    return decisions, errors, np.asarray(values.tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = frontier_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    runs = project / 'runs'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_candidate_span_oracle',
              run_root=str(runs / RUN), release_root=str(project / 'releases' / f'{RUN}-release'),
              allowed_gpus=[4], source_controls_root=rt['learned_checkpoint'],
              consensus_parent=rt['learned_checkpoint'], blind_prior_parent=rt['learned_checkpoint'])
    rt['candidate_roots'] = [str(runs / R31_TRANSFER_RUNS[arm]) for arm in ARMS]
    rt['external_releases'].extend(rt['candidate_roots'])
    return rt


def frozen_heads(rt, contract):
    baseline = frozen_transfer(dict(rt, run_root=rt['learned_checkpoint'], r31_native_transfer=LEARNED),
                               contract).head
    loaders = (frozen_consensus, frozen_consensus, frozen_blind_prior, frozen_blind_prior)
    native_indices = (3, 3, 2, 2)
    models = tuple(
        (load(dict(rt, run_root=root, r31_native_transfer=arm), contract).head, mode)
        for arm, root, load, mode in zip(ARMS, rt['candidate_roots'], loaders, native_indices, strict=True)
    )
    return baseline, models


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
        baseline, models = frozen_heads(rt, contract)
        predict_frozen(rt, partial(evaluate, baseline=baseline, alternatives=models), SCENES, CONTROLS, MODES,
                       native_evidence=False, label='R31_CANDIDATE_SPAN', diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=NOMINAL)


if __name__ == '__main__':
    main()
