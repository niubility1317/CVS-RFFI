"""Attribute final-solve innovation errors on registered source-U replay."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import replay_guided_solver as solver
from .factorized_iq_restore import power, real_dot
from .factorized_iq_study import bank
from .observation_gain_train import SCENES, simulate_packet
from .prepare_simulator_phase_targets import RF
from .simulator_supervised_iq import reference_gauge
from .source_pair_consistency_study import NATIVE, PAIR_RUN, covered_indices, load_candidates
from .supported_iq_model import frame_masks


PARENT = "20261211-phase1-simulator-supervised-normal-lora-wisig-m1-r02"
ARMS = ("trace_gain_cg", "trace_exact_curvature")
SEEDS = {"wisig": 2026122321, "lora": 2026122329}
CELLS = ("estimated", "exact_measurement", "exact_action", "both_exact")


def replay_array(value):
    # Archived simulator dependencies may have a different NumPy class than Torch.
    dtype = np.complex64 if value.dtype == torch.complex64 else np.complex128
    return np.frombuffer(value.numpy().tobytes(), dtype=dtype).reshape(value.shape)


def replay_tensor(values, template):
    dtype = np.complex64 if template.dtype == torch.complex64 else np.complex128
    array = np.stack(values).astype(dtype, copy=False)
    return torch.frombuffer(bytearray(array.tobytes()), dtype=template.dtype).reshape_as(template)


class ReplayBatch:
    """Evaluate the exact real-linear receive operators in the registered reference gauge."""

    def __init__(self, actions):
        self.actions = actions

    def apply(self, x):
        return replay_tensor([a(v) for a, v in zip(self.actions, replay_array(x), strict=True)], x)

    def adjoint(self, y):
        return replay_tensor([a.adjoint_iq(v) for a, v in zip(self.actions, replay_array(y), strict=True)], y)


def replay(side, raw, reference, observed, signal, packet_ids, receivers, scenes, delayed, policy):
    actions = []
    for x, xref, y, z, pid, rx, scene, causal in zip(
            raw, reference, observed, signal, packet_ids, receivers, scenes, delayed, strict=True):
        _, ref, new_y, new_z, _, action = simulate_packet(
            x, pid, rx, SCENES[scene], causal, *RF[side], policy, normalized=True, oracle=True)
        np.testing.assert_array_equal(new_y, y)
        np.testing.assert_array_equal(new_z, z)
        dot = np.vdot(ref.astype(np.complex128), xref)
        if abs(dot) <= 1e-10:
            raise ValueError("Degenerate exact-replay phase gauge")
        gauge = dot / abs(dot)
        np.testing.assert_allclose(ref * gauge, xref, atol=1e-6, rtol=1e-6)
        action.main *= gauge.conjugate()
        action.image *= gauge
        np.testing.assert_allclose(action(xref), z, atol=3e-6, rtol=3e-5)
        actions.append(action)
    return ReplayBatch(actions)


def shape_nmse(x, target, support):
    a, b = support * x, support * target
    similarity = (a.conj() * b).mean(-1, keepdim=True).abs().square()
    return (1. - similarity / (power(a) * power(b)).clamp_min(1e-12)).clamp(0., 1.)


def decompose(learned, exact, measurement, truth, point):
    exact_projected = exact.apply(point)
    estimated_projected = learned.apply(point)
    reference = truth - exact_projected
    measured_error = measurement - truth
    action_error = exact_projected - estimated_projected
    approximate = measurement - estimated_projected
    torch.testing.assert_close(approximate - reference, measured_error + action_error, atol=2e-6, rtol=1e-5)
    result = (
        power(reference),
        power(measured_error),
        power(action_error),
        2. * real_dot(measured_error, action_error),
        power(approximate - reference),
    )
    torch.testing.assert_close(result[1] + result[2] + result[3], result[4], atol=1e-7, rtol=1e-5)
    return result


def audit_draw(model, observed, signal, reference, delayed, exact):
    calls = []
    update = solver.two_updates

    def capture(*args, **kwargs):
        calls.append((args, kwargs))
        return update(*args, **kwargs)

    with patch.object(solver, "two_updates", capture):
        state = model(observed, details=True)
    if len(calls) != 2 or calls[-1][1].get("rhs_weight") is not None:
        raise ValueError("Expected two matched, fixed-precision unfolded solves")
    (learned, weight, measurement, prior, initial, ridge, support), controls = calls[-1]
    scale = state.raw.scale
    truth, xref = signal / scale, reference / scale
    _, valid_support = frame_masks(truth, delayed.to(truth.real.dtype))
    torch.testing.assert_close(initial, state.raw.solver.first)
    torch.testing.assert_close(measurement, state.measured)
    torch.testing.assert_close(exact.apply(xref), truth, atol=4e-6, rtol=4e-5)
    target = reference_gauge(xref, initial, valid_support)
    shape_start = shape_nmse(initial, xref, valid_support)
    shape_target = valid_support * (target - initial)
    outcome = {
        "matched_clock": (state.delay_logit >= 0) == delayed,
        "received_nmse": power(observed / scale - truth),
        "learned_forward_nmse": power(learned.apply(xref) - truth),
        "shape_start": shape_start,
    }
    for stem, point in (("warm", initial), ("prior", prior)):
        for name, term in zip(("true", "measurement", "operator", "interaction", "total"),
                              decompose(learned, exact, measurement, truth, point), strict=True):
            outcome[f"{stem}_{name}_power"] = term
    for cell, action, y in zip(CELLS, (learned, learned, exact, exact),
                               (measurement, truth, measurement, truth), strict=True):
        out = update(action, weight, y, prior, initial, ridge, support, **controls)
        if cell == CELLS[0]:
            torch.testing.assert_close(out, state.inverse, atol=1e-7, rtol=1e-6)
        edit = valid_support * (out - initial)
        parallel = real_dot(edit, shape_target) / power(shape_target).clamp_min(1e-10).sqrt()
        outcome[f"{cell}_shape"] = shape_nmse(out, xref, valid_support)
        outcome[f"{cell}_truth_closure"] = power(truth - exact.apply(out))
        outcome[f"{cell}_signed_edit"] = parallel
        outcome[f"{cell}_orthogonal_edit"] = (power(edit) - parallel.square()).clamp_min(0.).sqrt()
    return {name: value[:, 0] for name, value in outcome.items()}


def summarize(values):
    stats = {"packets": len(values["shape_start"])}
    for name, data in values.items():
        if name == "matched_clock":
            continue
        if not bool(data.isfinite().all()):
            raise ValueError(f"Nonfinite innovation audit metric {name}")
        stats[name] = float(data.median())
    for cell in CELLS[1:]:
        delta = values[f"{cell}_shape"] - values["estimated_shape"]
        stats[f"{cell}_change"] = dict(mean=float(delta.mean()), median=float(delta.median()),
                                        improved=int((delta < -1e-6).sum()), harmed=int((delta > 1e-6).sum()))
    joint = values["both_exact_shape"] - values["exact_measurement_shape"]
    joint -= values["exact_action_shape"] - values["estimated_shape"]
    stats["shape_interaction_mean"] = float(joint.mean())
    return stats


@torch.no_grad()
def audit(project, side, output, *, smoke=False):
    data, _, reserved = bank(project, side)
    fit, held = covered_indices(project, side, data["causal"], reserved, shared_geometry=True, expanded_source=True)
    if (len(fit), len(held)) != (10800, 360):
        raise ValueError("Unexpected registered source-U support")
    if smoke:
        route = data["causal"][held].bool()
        held = torch.cat((held[~route][:2], held[route][:2])).sort().values
    release = project / "releases" / f"{PAIR_RUN}-release"
    sys.path.insert(0, str(release / "code"))
    with (release / "experiments/pamf_lora_main/observation_gain_recipe.json").open(encoding="utf-8") as f:
        policy = json.load(f)["sampling"]
    pair_root = project / "runs" / PAIR_RUN / side
    with np.load(pair_root / "expanded_selection.npz", allow_pickle=False) as selected:
        selections = [selected[k][held.tolist()] for k in ("fit_ids", "fit_rx", "scenes", "causal")]
    nets = load_candidates(project / "runs" / PARENT / side / "models", side, SEEDS[side], ARMS, device="cpu",
                           full_coverage=True, shared_geometry=True, expanded_source=True)
    fields = {arm: [] for arm in ARMS}
    for first in range(0, len(held), 8):
        sl = slice(first, first + 8)
        ids = held[sl]
        raw, ref, y, z = (data[name][ids] for name in ("clean", "reference", "observed", "signal"))
        if raw.shape[-1] != NATIVE[side][0]:
            raise ValueError("Wrong native packet width")
        timing = data["causal"][ids].bool()
        np.testing.assert_array_equal(timing.tolist(), selections[-1][sl].astype(bool))
        exact = replay(side, *(replay_array(a) for a in (raw, ref, y, z)),
                       *(v[sl].tolist() for v in selections), policy)
        for arm, net in zip(ARMS, nets, strict=True):
            a, b = (audit_draw(net, y[:, draw], z, ref, timing[:, None], exact) for draw in (0, 1))
            fields[arm].append({k: a[k] & b[k] if k == "matched_clock" else .5 * (a[k] + b[k]) for k in a})
        if first % 64 == 0 or first + 8 >= len(held):
            print("FROZEN_SOLVER_INNOVATION_ROWS", side, min(first + 8, len(held)), len(held), flush=True)
    report = {"side": side, "fit": len(fit), "held": len(held), "draws": 2, "arms": {}}
    scene = torch.as_tensor(selections[2].tolist())
    delayed = torch.as_tensor(selections[3].tolist()).bool()
    for arm, buffers in fields.items():
        values = {k: torch.cat([b[k] for b in buffers]) for k in buffers[0]}
        good = values["matched_clock"]
        subsets = {"all": torch.ones_like(good), "clock_matched": good, "clock_unmatched": ~good,
                   "native": good & ~delayed, "delayed": good & delayed}
        subsets.update((name, good & (scene == i)) for i, name in enumerate(SCENES))
        report["arms"][arm] = {"matched_clock": int(good.sum()), "subsets": {
            name: summarize({k: v[subset] for k, v in values.items()})
            for name, subset in subsets.items() if bool(subset.any())
        }}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print("FROZEN_SOLVER_INNOVATION_COMPLETE", side, len(held), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("side", choices=tuple(SEEDS))
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit(args.project, args.side, args.output, smoke=args.smoke)


if __name__ == "__main__":
    main()
