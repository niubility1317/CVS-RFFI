"""Localize receiver mismatch with source-only output-coordinate corrections."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import sys
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import observation_gain_action_components as parent
from .observation_gain import load_observation_restorer
from .shared_iq_restorer import ShortReceiveAction

RUN = "20261206-diagnostic-source-v-response-calibration-lora-wisig-s2026120541-r112"
DRIFT_RUN = "20261206-diagnostic-source-v-response-drift-lora-wisig-s2026120541-r113"
MODULE = "experiments.pamf_lora_main.observation_gain_response_calibration"
MODES = ("learned", "phase", "gain_phase", "delay", "gain_delay", "fir", "exact")
DRIFT_MODES = ("learned", "fir", "ramp_fir", "windowed_ramp_fir", "exact")
MAX_SHIFT, HALF_FIR, RIDGE, PROBE_SEED = 48, 4, .001, 2026120717
TIMING_WINDOWS, MAX_DRIFT_CYCLES, DRIFT_OVERSAMPLE = 8, 32, 4
read, write, atomic, shared = parent.read, parent.write, parent.atomic, parent.shared
exact, axes = parent.exact, parent.axes


class CorrectedAction(NamedTuple):
    action: object
    correction: ShortReceiveAction

    @property
    def channel(self):
        return self.action.channel

    def apply(self, value):
        return self.correction.apply(self.action.apply(value))

    def adjoint(self, value):
        return self.action.adjoint(self.correction.adjoint(value))


class RotatedAction(NamedTuple):
    action: CorrectedAction
    rotation: torch.Tensor

    @property
    def channel(self):
        return self.action.channel

    def apply(self, value):
        return self.rotation * self.action.apply(value)

    def adjoint(self, value):
        return self.action.adjoint(self.rotation.conj() * value)


def scalar_fit(estimate, target):
    return (estimate.conj() * target).sum(-1, keepdim=True) / estimate.abs().square().sum(-1, keepdim=True).clamp_min(1e-10)


def shifted_fit(estimate, target, window_count=1):
    windows = F.pad(estimate, (MAX_SHIFT, MAX_SHIFT)).unfold(-1, 2 * MAX_SHIFT + 1, 1)
    cross = (windows.conj() * target.unsqueeze(-1)).sum(-2)
    energy = windows.abs().square().sum(-2).clamp_min(1e-10)
    score = cross.abs().square() / energy
    if window_count > 1:
        samples = zip(windows.tensor_split(window_count, dim=-2), target.tensor_split(window_count, dim=-1), strict=True)
        # Sum local match energies; opposite phases across windows cannot cancel the timing evidence.
        score = sum((portion.conj() * signal.unsqueeze(-1)).sum(-2).abs().square()
                    / portion.abs().square().sum(-2).clamp_min(1e-10) for portion, signal in samples)
    index = score.argmax(-1, keepdim=True)
    shifted = windows.gather(-1, index[:, None].expand(-1, estimate.shape[-1], -1)).squeeze(-1)
    return MAX_SHIFT - index, shifted, cross.gather(-1, index) / energy.gather(-1, index)


def ridge_taps(shifted, target, gain):
    windows = F.pad(shifted, (HALF_FIR, HALF_FIR)).unfold(-1, 2 * HALF_FIR + 1, 1).flip(-1)
    normal = windows.mH @ windows
    energy = normal.diagonal(dim1=-2, dim2=-1).real.mean(-1, keepdim=True).clamp_min(1e-10)
    identity = torch.eye(normal.shape[-1], dtype=normal.dtype, device=normal.device)
    rhs = windows.mH @ (target - gain * shifted).unsqueeze(-1)
    taps = torch.linalg.solve(normal + RIDGE * energy.unsqueeze(-1) * identity, rhs).squeeze(-1)
    taps[:, HALF_FIR] += gain[:, 0]
    return taps


def make_filter(taps, center, length):
    margin = MAX_SHIFT + HALF_FIR
    width = 1 << (length + 2 * margin - 1).bit_length()
    offsets = torch.arange(taps.shape[-1], device=taps.device) - taps.shape[-1] // 2
    impulse = taps.new_zeros((len(taps), width))
    impulse.scatter_(-1, (center + offsets).remainder(width), taps)
    return ShortReceiveAction(torch.fft.fft(impulse), margin, RIDGE)


def calibrate(action, estimate, target):
    gain = scalar_fit(estimate, target)
    amplitude = gain.abs()
    phase = torch.where(amplitude > 1e-8, gain / amplitude.clamp_min(1e-8), torch.ones_like(gain))
    delay, shifted, aligned_gain = shifted_fit(estimate, target)
    zero = torch.zeros_like(delay)
    one = torch.ones_like(gain)
    params = {
        "phase": (phase, zero), "gain_phase": (gain, zero), "delay": (one, delay),
        "gain_delay": (aligned_gain, delay),
    }
    operations = {name: CorrectedAction(action, make_filter(taps, shift, estimate.shape[-1]))
                  for name, (taps, shift) in params.items()}
    # Keep the same intermediate boundary crop used when fitting the delayed residual.
    taps = ridge_taps(shifted, target, aligned_gain)
    operations["fir"] = CorrectedAction(operations["delay"], make_filter(taps, zero, estimate.shape[-1]))
    stats = dict(delay_samples=delay.flatten().tolist(), abs_phase_rad=phase.angle().abs().flatten().tolist(),
                 gain_magnitude=amplitude.flatten().tolist())
    return operations, stats


def drift_rotation(estimate, target):
    length = estimate.shape[-1]
    width = DRIFT_OVERSAMPLE * length
    limit = MAX_DRIFT_CYCLES * DRIFT_OVERSAMPLE
    offsets = torch.arange(-limit, limit + 1, device=estimate.device)
    spectrum = torch.fft.fft(estimate.conj() * target, n=width)
    offset = offsets[spectrum[:, offsets.remainder(width)].abs().argmax(-1)]
    positions = torch.arange(length, device=estimate.device)
    phase = 2. * torch.pi * offset[:, None] * positions / width
    return torch.polar(torch.ones_like(phase), phase), offset / DRIFT_OVERSAMPLE


def drift_calibrate(action, estimate, target, window_count):
    delay, shifted, _ = shifted_fit(estimate, target, window_count)
    rotation, cycles = drift_rotation(shifted, target)
    unrotated = target * rotation.conj()
    gain = scalar_fit(shifted, unrotated)
    delayed = CorrectedAction(action, make_filter(torch.ones_like(gain), delay, estimate.shape[-1]))
    taps = ridge_taps(shifted, unrotated, gain)
    composite = CorrectedAction(delayed, make_filter(taps, torch.zeros_like(delay), estimate.shape[-1]))
    return RotatedAction(composite, rotation), delay.flatten().tolist(), cycles.tolist()


def pressure_readouts(model, raw, noiseless, oracle, fit_probe, held_probe, *, drift=False):
    noise = raw - noiseless
    cfg = model.config
    original = cfg["solve_strength"], cfg["cg_steps"]
    if original != axes.SOLVERS["fixed"]:
        raise ValueError("Expected archived R105 solve settings")
    learned, estimate_action = None, model.receive_action

    def capture(*inputs):
        nonlocal learned
        learned = estimate_action(*inputs)
        return learned

    cfg["solve_strength"], cfg["cg_steps"] = axes.SOLVERS["strong"]
    try:
        with patch.object(model, "receive_action", new=capture):
            result = [model._restore(raw, known_noise=noise).restored]
        estimate, oracle_fit = learned.apply(fit_probe), oracle.apply(fit_probe)
        corrected, stats = calibrate(learned, estimate, oracle_fit)
        if drift:
            corrected = {"fir": corrected["fir"]}
            for mode, windows in (("ramp_fir", 1), ("windowed_ramp_fir", TIMING_WINDOWS)):
                action, delay, cycles = drift_calibrate(learned, estimate, oracle_fit, windows)
                corrected[mode] = action
                stats[f"{mode}_delay_samples"] = delay
                stats[f"{mode}_cycles"] = cycles
        operators = {"learned": learned, **corrected, "exact": oracle}
        target = oracle.apply(held_probe)
        denominator = target.abs().square().mean(-1).clamp_min(1e-10)
        for name, action in operators.items():
            held_error = (action.apply(held_probe) - target).abs().square().mean(-1) / denominator
            stats[f"held_probe_nmse_{name}"] = held_error.tolist()
            if name != "learned":
                with patch.object(model, "receive_action", return_value=action):
                    result.append(model._restore(raw, known_noise=noise).restored)
    finally:
        cfg["solve_strength"], cfg["cg_steps"] = original
    return result, stats


def spec(runtime):
    rt = read(runtime)
    project = Path(rt["project"])
    run = rt["run_id"]
    root = project / "runs" / run
    if (run not in (RUN, DRIFT_RUN) or Path(rt["run_root"]) != root
            or Path(rt["release_root"]) != project / "releases" / f"{run}-release"):
        raise ValueError("Expected the immutable source response calibration")
    parent_rt, _, parent_root, prior = parent.spec(project / "releases" / f"{parent.RUN}-release" / "runtime.json")
    if read(parent_root / "state.json") != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0):
        raise ValueError("Expected the completed R110 action reference")
    return rt, project, root, parent_rt, parent_root, prior


def matched_panel(project, parent_rt, parent_root, side):
    return (parent.frozen(parent_rt, parent_root, side) if side == "lora" else parent.completed_wisig(project))


def qpsk(batch, length, device, rng):
    signs = torch.randint(0, 2, (batch, length, 2), device=device, generator=rng).float() * 2 - 1
    return torch.view_as_complex(signs) * 2**-.5


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, parent_rt, parent_root, prior = spec(runtime)
    _, _, _, r105_rt, r105, cfg = prior
    release_code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(release_code))
    from leo_practical import channel

    if Path(channel.__file__).resolve().parents[1] != release_code:
        raise ValueError("Expected the current registered source simulator")
    shared.prior.base.numerical_policy()
    exact.replay.protocol.verify_weights(r105, side, r105_rt, cfg)
    source, source_ids, _ = shared.source_access(rt, project, side)
    model = load_observation_restorer(r105 / side / axes.ARM / "model.pt", "cuda")
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)

    def classify(wave):
        logits = reader(wave)
        count = shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]
        if logits.shape != (len(wave), count) or not bool(logits.isfinite().all()):
            raise FloatingPointError("Invalid source-only frozen recognition")
        return logits.argmax(-1).tolist()

    smoke = shared.source_iq_tensor(exact.replay.protocol.original.packets(source, source_ids[:2], side), "cuda")
    smoke_np = np.asarray(smoke.tolist(), dtype=np.complex64)
    y, _, operators = parent.prepare_batch(smoke_np, smoke_np, "clean", (None,) * len(smoke), "cuda")
    rng = torch.Generator(device="cuda").manual_seed(PROBE_SEED + 1)
    drift = rt["run_id"] == DRIFT_RUN
    modes = DRIFT_MODES if drift else MODES
    waves, _ = pressure_readouts(model, smoke, y, operators[-1], qpsk(*smoke.shape, smoke.device, rng),
                                 qpsk(*smoke.shape, smoke.device, rng), drift=drift)
    for wave in waves:
        classify(wave)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    ids, rx, day, previous = matched_panel(project, parent_rt, parent_root, side)
    if drift:
        reference_root = project / "runs" / RUN
        reference_rt = read(project / "releases" / f"{RUN}-release" / "runtime.json")
        if read(reference_root / "state.json") != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0):
            raise ValueError("The archived R112 calibration must be complete")
        r112 = frozen(reference_rt, reference_root, side)
        if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), r112[:3], strict=True)):
            raise ValueError("The R112 calibration must use the same packet order")
    clean, render = exact.replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    rows = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[rows], ids):
        raise ValueError("Calibration packet order must match frozen R110")
    indices = exact.replay.tensor(rows, "cpu")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    batch = shared.prior.stage.BATCH[side]
    rng = torch.Generator(device="cuda").manual_seed(PROBE_SEED)
    fit = qpsk(len(ids), clean.shape[-1], smoke.device, rng)
    held = qpsk(len(ids), clean.shape[-1], smoke.device, rng)
    matrix, diagnostics = [], {}
    for index, scene in enumerate(exact.VIEWS):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        observed = frame.received[indices]
        chunks, metrics = [], {}
        for begin in range(0, len(ids), batch):
            end = min(len(ids), begin + batch)
            raw = observed[begin:end]
            y, _, operators = parent.prepare_batch(clean[begin:end], np.asarray(raw.tolist(), dtype=np.complex64),
                    scene, (lambda i=i: render(i, scene) for i in range(begin, end)), "cuda")
            result, stats = pressure_readouts(model, raw.cuda(), y, operators[-1], fit[begin:end], held[begin:end],
                                             drift=drift)
            chunks.append([classify(wave) for wave in result])
            for key, values in stats.items():
                metrics.setdefault(key, []).extend(values)
        decisions = np.concatenate(chunks, axis=-1).astype(np.int16)
        for mode in ("learned", "exact"):
            if not np.array_equal(decisions[modes.index(mode)], previous[index, parent.MODES.index(f"strong_{mode}")]):
                raise ValueError(f"R110 {mode} strong decisions did not exactly replay")
        if drift and not np.array_equal(decisions[modes.index("fir")], r112[3][index, MODES.index("fir")]):
            raise ValueError("The unchanged R112 FIR prediction did not exactly replay")
        if not all(np.isfinite(values).all() for values in metrics.values()):
            raise FloatingPointError("Nonfinite diagnostic correction")
        diagnostics[scene] = {key: np.quantile(values, [.1, .5, .9]).tolist() for key, values in metrics.items()}
        matrix.append(decisions)
        print("SOURCE_RESPONSE_CALIBRATION_PREDICTED", side, scene, len(ids), flush=True)
    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(matrix))
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", count=exact.COUNT,
          code_commit=rt["code_commit"], modes=list(modes), cases=list(exact.VIEWS),
          exact_observed_replay=True, source_truth_reads=0, target_reads=0, diagnostics=diagnostics))


def frozen(rt, root, side):
    folder = root / side
    proof = read(folder / "prediction.json")
    modes = DRIFT_MODES if rt["run_id"] == DRIFT_RUN else MODES
    expected = dict(status="PREDICTIONS_FROZEN", count=exact.COUNT, code_commit=rt["code_commit"],
                    modes=list(modes), cases=list(exact.VIEWS), exact_observed_replay=True,
                    source_truth_reads=0, target_reads=0)
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError("Incomplete frozen source response matrix")
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions = (saved[key] for key in ("ids", "rx", "day", "decisions"))
    if decisions.shape != (len(exact.VIEWS), len(modes), exact.COUNT):
        raise ValueError("Invalid source response predictions")
    return ids, rx, day, decisions


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, parent_rt, parent_root, prior = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Independent scoring requires both source panels to freeze")
    matrices = {side: frozen(rt, root, side) for side in shared.WIDTH}
    cfg = prior[-1]["source_screen"]
    drift = rt["run_id"] == DRIFT_RUN
    modes = DRIFT_MODES if drift else MODES
    pairs = [(mode, "learned") for mode in modes[1:]]
    if drift:
        pairs += [("ramp_fir", "fir"), ("windowed_ramp_fir", "ramp_fir"), ("exact", "windowed_ramp_fir")]
    else:
        pairs += [("gain_phase", "phase"), ("gain_delay", "gain_phase"), ("gain_delay", "delay"),
                  ("fir", "gain_delay"), ("exact", "fir")]
    for side, (ids, rx, day, decisions) in matrices.items():
        old = matched_panel(project, parent_rt, parent_root, side)
        if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), old[:3], strict=True)):
            raise ValueError("Frozen response predictions differ from the R110 physical panel")
        truth = source_truth(project, side, ids, rx)
        cells = [np.flatnonzero(rx == key) for key in np.unique(rx)]
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        draws = np.concatenate([rng.choice(cell, (cfg["draws"], len(cell))) for cell in cells], axis=1)
        results = {}
        for index, scene in enumerate(exact.VIEWS):
            hits = dict(zip(modes, decisions[index] == truth, strict=True))
            contrasts = {}
            for mode, reference in pairs:
                a, b = hits[mode], hits[reference]
                delta = a.astype(np.int8) - b.astype(np.int8)
                contrasts[f"{mode}_vs_{reference}"] = dict(**shared.count_delta(a, b),
                    ci95_pp=np.quantile(delta[draws].mean(-1) * 100, [.025, .975]).tolist())
            results[scene] = dict(counts={key: int(row.sum()) for key, row in hits.items()}, contrasts=contrasts,
                                  rx={str(rx[cell[0]]): {k: int(v[cell].sum()) for k, v in hits.items()} for cell in cells})
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0,
              physical_packets=len(ids), results=results))


def dispatch(runtime):
    rt, _, root, *_ = spec(runtime)
    if set(rt["gpus"]) != set(shared.WIDTH) or len(set(rt["gpus"].values())) != 2:
        raise ValueError("Expected one registered GPU per side")
    root.mkdir()
    for side in shared.WIDTH:
        (root / side).mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(exact.replay.child, runtime, root, "predict", side, gpu, module=MODULE)
                    for side, gpu in rt["gpus"].items()]
            for job in jobs:
                job.result()
        for side in rt["gpus"]:
            frozen(rt, root, side)
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
        exact.replay.child(runtime, root, "score", module=MODULE)
    except (OSError, RuntimeError, ValueError, AssertionError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    atomic(root / "state.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0))


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources", "gpus")}
    project = PurePosixPath(rt["project"])
    run = ctx["run_id"]
    if run not in (RUN, DRIFT_RUN):
        raise ValueError("Unexpected response calibration release")
    rt.update(run_id=run, code_commit=release_commit(repo), runner=MODULE,
              run_root=str(project / "runs" / run), release_root=str(project / "releases" / f"{run}-release"))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("dispatch", "predict", "score", "publish"):
        command = sub.add_parser(action)
        if action == "publish":
            for option in ("repo", "output", "context", "ssh-config"):
                command.add_argument("--" + option, type=Path, required=True)
        else:
            command.add_argument("runtime", type=Path)
            if action == "predict":
                command.add_argument("side", choices=tuple(shared.WIDTH))
    options = vars(parser.parse_args())
    action = options.pop("action")
    dict(dispatch=dispatch, predict=predict, score=score, publish=publish)[action](**options)
