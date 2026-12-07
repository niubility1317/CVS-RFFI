"""Source-V R168 physical readout on the archived WiSig ten-channel panel."""

import argparse
import importlib
import os
from pathlib import Path
import subprocess
import sys
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import torch
from scipy.sparse import csr_matrix

from experiments.cric_dura_comparison.io import read, write
from .observation_gain_exact_source_v_action import action_from_trace, replay, shared
from .physical_inverse import ReplayAction
from .simulator_joint_restorer import SimulatorAction, SimulatorJointRestorer, SimulatorObservation


PANEL_RUN = "20261125-diagnostic-wisig-joint-sparse-full-s2026112511-r01"
PARENT_R168 = "20261207-diagnostic-source-v-simulator-measurement-carry-recovery-lora-wisig-s2026120541-r168"
READOUTS = ("raw", "exact_subtract", "r168_physical")
N, PACKETS = 256, 60
ORIGINAL, TOTAL = 44, 70
BATCH = 20
SEED = 2026112511
BOOTSTRAP_SEED = 2026120711


class BasisAction(NamedTuple):
    direct: torch.Tensor
    mirror: torch.Tensor | None

    @property
    def main(self):
        return self.direct[..., 0]

    def apply(self, wave):
        value = self.direct @ wave.unsqueeze(-1)
        if self.mirror is not None:
            value = value + self.mirror @ wave.conj().unsqueeze(-1)
        return value.squeeze(-1)

    def adjoint(self, wave):
        value = self.direct.mH @ wave.unsqueeze(-1)
        if self.mirror is not None:
            value = value + self.mirror.mT @ wave.conj().unsqueeze(-1)
        return value.squeeze(-1)


class AmplifiedAction(NamedTuple):
    base: object
    multiplier: torch.Tensor
    identity: torch.Tensor

    @property
    def main(self):
        return self.base.main

    def apply(self, wave):
        return self.multiplier * self.base.apply(wave) + self.identity * wave

    def adjoint(self, wave):
        return self.base.adjoint(self.multiplier * wave) + self.identity.conj() * wave


def archive(project):
    parent = project / "runs" / PANEL_RUN
    release = project / "releases" / f"{PANEL_RUN}-release"
    runtime = read(release / "runtime.json")
    if (runtime["run_id"], runtime["code_commit"], read(parent / "state.json")["status"]) != (
            PANEL_RUN, "54df5bb2db5668d86641b465cfbfef5d442e0c56", "ANALYZED"):
        raise ValueError("Expected the original independently scored ten-family panel")
    package = importlib.import_module("experiments.pamf_unrolled_restore")
    package.__path__.insert(0, str(release / "experiments" / "pamf_unrolled_restore"))
    code_root = release / "code"
    sys.path.insert(0, str(code_root))
    # Classifier bootstrap prepends its legacy release to sys.path. Bind the
    # simulator before loading that classifier so replay keeps the panel version.
    for name in ("leo_practical", "sat_channel", "training_controls"):
        module = importlib.import_module(name)
        if not Path(module.__file__).is_relative_to(code_root):
            raise ValueError(f"Unexpected archived simulator module: {module.__file__}")
    motion = importlib.import_module("experiments.pamf_unrolled_restore.wisig_path_motion_audit")
    if not Path(motion.__file__).is_relative_to(release):
        raise ValueError("Expected the archived channel generator")
    return parent, Path(runtime["source_cache"]), motion


def identity_pair(wave):
    eye = torch.eye(N, dtype=wave.dtype, device=wave.device).expand(len(wave), N, N)
    return BasisAction(eye, None)


def restore(wave, signal, operator, solver):
    raw = wave
    exact_subtract = raw - (raw - signal)
    zero = raw.real.new_zeros((len(wave), 1))
    physics = solver.physical_start(exact_subtract, SimulatorObservation(operator, zero))
    return torch.stack((raw, exact_subtract, physics.initial * physics.scale))


def iq(values, device):
    return shared.source_iq_tensor(np.asarray(values, dtype=np.complex64), device)


def relative_error(prediction, expected):
    return np.linalg.norm(prediction - expected, axis=-1) / np.maximum(np.linalg.norm(expected, axis=-1), 1e-12)


def validate_replay(observed, signal, old_observed, old_signal):
    error = max(relative_error(observed, old_observed).max(), relative_error(signal, old_signal).max())
    if not np.isfinite(error) or error > 4e-6:
        raise ValueError(f"Regenerated stimulus differs from archived source V: {error:.6g}")
    return float(error)


def practical_action(parts, clean, ids, sessions):
    from leo_practical import Config, ChannelStream, ResidualChannel, receiver_for_session, stable_seed
    from experiments.pamf_unrolled_restore.wisig_dura_stress_data import harder

    profile, route, scene = parts
    cfg = Config(fs_hz=25e6, fc_hz=2462e6, scenario=scene, processing_route=route,
                 mode="post_sync", equalization_enabled=False, boundary="reflect")
    if profile == "strong":
        cfg = harder(cfg)
    channel = ChannelStream if route == "full" else ResidualChannel
    observed, signals, ops = [], [], []
    for wave, ident, session in zip(clean, ids, sessions, strict=True):
        seed = stable_seed(2026101901, "restoration/validation/draw0", scene, str(ident))
        receiver = receiver_for_session(cfg, 2026101902, session)
        stream = channel(cfg, seed, receiver)
        value, meta, trace = stream.process(wave, return_traces=True, return_operator=True)
        gain = 10.0 ** (meta["agc_gain_db"] / 20)
        if route == "full":
            action, _ = action_from_trace(wave, slice(0, N), stream.history_size, meta, trace)
        else:
            kernel = trace["residual_kernel"]
            np.testing.assert_array_equal(trace["image_kernel"], kernel.conj())
            history = len(kernel) - 1
            rows = np.arange(N)
            padded = np.pad(rows, (history, 0), mode="reflect")
            cols = padded[history + rows[:, None] - np.arange(len(kernel))]
            matrix = csr_matrix((np.tile(kernel, N), (np.repeat(rows, len(kernel)), cols.ravel())), shape=(N, N))
            matrix.eliminate_zeros()
            action = ReplayAction(matrix, gain * trace["operator_main"], gain * trace["operator_image"])
        observed.append(value)
        signals.append(gain * trace["pre_agc_signal"])
        ops.append(action)
    return np.asarray(observed), np.asarray(signals), ops


def legacy_basis(simulate, clean, family, view, seed):
    # The simulator chooses a packet-dependent AGC. Measure it once, then keep
    # the applied multiplier fixed for every basis vector from the same draw.
    import sat_channel

    fixed = []

    def record_agc(wave, target_rms=1., resid_db=None):
        norm = torch.sqrt((wave.real.square() + wave.imag.square()).mean(1).clamp_min(1e-12))
        gains = float(target_rms) / norm
        residual = None if resid_db is None else 10. ** (resid_db / 20.)
        fixed.append((gains[:, None], None if residual is None else residual[:, None]))
        return apply_agc(wave)

    def apply_agc(wave, target_rms=1., resid_db=None):
        gain, residual = fixed[0]
        value = wave * gain
        return value if residual is None else value * residual

    with patch.object(sat_channel, "apply_mild_agc", record_agc):
        observed, signal, _ = simulate(clean, family, view, seed, reference=True)

    def probe(wave):
        with patch.object(sat_channel, "apply_mild_agc", apply_agc):
            return simulate(wave, family, view, seed, reference=True)[1]

    return observed, signal, probe


def synthetic_action(tool, family, view, slot, clean):
    panel = tool.panel
    seed = SEED + 1000 + slot - len(tool.practical.CELLS)
    if family in ("legacy_sat", "weak_leo"):
        observed, signal, probe = legacy_basis(panel.earlier.simulate, clean, family, view, seed)
    else:
        generate = panel.extra_channel if family in panel.EXTRA else panel.earlier.simulate

        def simulate(wave):
            return generate(wave, family, view, seed, reference=True)

        observed, signal, _ = simulate(clean)

        def probe(wave):
            return simulate(wave)[1]
    widely_linear = family in ("weak_leo", "legacy_sat", "image_ar")
    direct = np.empty((len(clean), N, N), dtype=np.complex64)
    mirror = np.empty_like(direct) if widely_linear else None
    basis = np.zeros_like(clean)
    for col in range(N):
        basis[:, col] = 1.
        real_axis = probe(basis)
        if widely_linear:
            basis[:, col] = 1j
            imag_axis = -1j * probe(basis)
            direct[:, :, col] = (real_axis + imag_axis) / 2
            mirror[:, :, col] = (real_axis - imag_axis) / 2
        else:
            direct[:, :, col] = real_axis
        basis[:, col] = 0.
    return observed, signal, (direct, mirror)


def packed(ops, part, device):
    if isinstance(ops, list):
        return SimulatorAction.pack(ops[part], device)
    direct, mirror = ops
    return BasisAction(iq(direct[part], device), None if mirror is None else iq(mirror[part], device))


def double_action(clean, signal):
    energy = np.sum(abs(clean)**2, axis=-1, keepdims=True).clip(1e-18)
    gain = np.sum(clean.conj() * signal, axis=-1, keepdims=True) / energy
    aligned = gain * clean
    factor = np.sqrt(2.)
    amplified = aligned + factor * (signal - aligned)
    renorm = np.sqrt(np.sum(abs(signal)**2, axis=-1, keepdims=True)
                     / np.sum(abs(amplified)**2, axis=-1, keepdims=True).clip(1e-18))
    return factor * renorm, (1. - factor) * renorm * gain


def frozen_panel(source_cache, history, tool):
    _, previous, _ = tool.fresh_source(source_cache)
    clean, ids, sessions = tool.fresh_source(source_cache, SEED, previous)
    with np.load(history / "paired.npz", allow_pickle=False) as data:
        if not np.array_equal(clean, data["clean"]):
            raise ValueError("The recovered ID order must match the archived clean IQ exactly")
        observed = data["received"]
    with np.load(history / "reference.npz", allow_pickle=False) as data:
        signal = data["signal"]
    folder = source_cache / "validation"
    public_ids = np.load(folder / "physical_ids.npy", allow_pickle=False)
    rows = {value: i for i, value in enumerate(public_ids.tolist())}
    order = np.array([rows[value] for value in ids.tolist()])
    rx, day = (np.load(folder / f"{name}.npy", allow_pickle=False)[order] for name in ("rx", "day"))
    if (clean.shape != (PACKETS, N) or observed.shape != (TOTAL, PACKETS, N) or signal.shape != observed.shape
            or len(set(ids)) != PACKETS or len(set(zip(rx, day))) != 15):
        raise ValueError("Expected 60 registered source V packets and 70 archived conditions")
    return clean, ids, rx, day, sessions, observed, signal


@torch.no_grad()
def predict(rt):
    project, root = Path(rt["project"]), Path(rt["run_root"])
    history, cache, tool = archive(project)
    if len(tool.parent.LABELS) != TOTAL or len(tool.panel.LABELS) != ORIGINAL:
        raise ValueError("Archived condition matrix changed")
    shared.prior.base.numerical_policy()
    device = "cuda"
    source, ids_u, _ = shared.source_access(rt, project, "wisig")
    smoke = iq(replay.protocol.original.packets(source, ids_u[:2], "wisig"), device)
    reader = shared.route.joint.source_teacher(rt, "wisig", differentiable=False)
    solver = SimulatorJointRestorer()

    def classify(wave):
        logits = reader(wave)
        if logits.shape != (len(wave), 6) or not torch.isfinite(logits).all():
            raise ValueError(f"Invalid frozen WiSig logits: {tuple(logits.shape)}")
        return np.asarray(logits.argmax(-1).tolist())

    smoke_result = restore(smoke, smoke, identity_pair(smoke), solver)
    torch.testing.assert_close(smoke_result[-1], smoke, rtol=2e-6, atol=2e-7)
    classify(smoke_result[-1])
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS WiSig", flush=True)

    clean, ids, rx, day, sessions, observed, signal = frozen_panel(cache, history, tool)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    decisions = np.empty((TOTAL + 1, len(READOUTS), PACKETS), np.int16)
    nmse = np.empty_like(decisions, dtype=np.float64)
    traces = {}
    base_labels = list(tool.panel.LABELS)
    doubled = dict(zip(tool.parent.doubled.SLOTS, range(ORIGINAL, TOTAL), strict=True))

    def run(slot, ops=None, amp=None):
        for start in range(0, PACKETS, BATCH):
            part = slice(start, start + BATCH)
            reference = iq(clean[part], device)
            if slot < 0:
                wave = noiseless = reference
                operator = identity_pair(reference)
            else:
                wave, noiseless = (iq(array[slot, part], device) for array in (observed, signal))
                operator = packed(ops, part, device)
                if amp is not None:
                    operator = AmplifiedAction(operator, *(iq(value[part], device) for value in amp))
            if not torch.isfinite(wave).all() or not torch.isfinite(noiseless).all():
                raise FloatingPointError("Nonfinite source observation")
            probe = iq(rng.standard_normal(reference.shape) + 1j * rng.standard_normal(reference.shape), device)
            forward = operator.apply(reference)
            err = (forward - noiseless).norm(dim=-1) / noiseless.norm(dim=-1).clamp_min(1e-12)
            dot_forward = (probe.conj() * forward).real.sum(-1)
            dot_adjoint = (operator.adjoint(probe).conj() * reference).real.sum(-1)
            adj_err = (dot_forward - dot_adjoint).abs() / (
                probe.norm(dim=-1) * forward.norm(dim=-1)).clamp_min(1e-12)
            if err.max() > 6e-6 or adj_err.max() > 3e-6:
                raise ValueError(f"Forward or real-adjoint mismatch at condition {slot}: {err.max()}, {adj_err.max()}")
            values = restore(wave, noiseless, operator, solver)
            if not torch.isfinite(values).all():
                raise FloatingPointError(f"Nonfinite R168 readout at condition {slot}")
            decisions[slot+1, :, part] = np.stack([classify(value) for value in values])
            error = (values - reference).abs().square().mean(-1) / reference.abs().square().mean(-1).clamp_min(1e-12)
            nmse[slot+1, :, part] = error.tolist()
            traces.setdefault(slot, []).append([float(err.max()), float(adj_err.max())])

    run(-1)
    replay_errors = {}
    for slot, label in enumerate(base_labels):
        family, *parts = label.split("/")
        if family == "practical":
            observed_check, signal_check, ops = practical_action(parts, clean, ids, sessions)
        else:
            observed_check, signal_check, ops = synthetic_action(tool, family, parts[0], slot, clean)
        replay_errors[label] = validate_replay(observed_check, signal_check, observed[slot], signal[slot])
        run(slot, ops)
        print("CONDITION_FROZEN", label, PACKETS, flush=True)
        if slot in doubled:
            j = doubled[slot]
            label2 = tool.parent.LABELS[j]
            sig2, obs2 = tool.parent.doubled.double_impairment(clean, signal[slot], observed[slot])
            replay_errors[label2] = validate_replay(obs2, sig2, observed[j], signal[j])
            run(j, ops, amp=double_action(clean, signal[slot]))
            print("CONDITION_FROZEN", label2, PACKETS, flush=True)

    with (root / "predictions.npz").open("xb") as out:
        np.savez(out, ids=ids, rx=rx, day=day, decisions=decisions, nmse=nmse)
    labels = ("clean", *tool.parent.LABELS)
    write(root / "prediction.json", dict(status="PREDICTIONS_FROZEN", code_commit=rt["code_commit"],
          labels=labels, readouts=READOUTS, packets=PACKETS, frozen_source=history.name,
          source_truth_reads=0, target_reads=0, replay_errors=replay_errors,
          forward_and_adjoint_max={labels[i+1]: np.max(errors, axis=0).tolist() for i, errors in traces.items()}))
    print("PREDICTIONS_FROZEN", len(labels), PACKETS, flush=True)


def score(rt):
    from .unified_inherited_v_truth import source_truth

    root = Path(rt["run_root"])
    proof = read(root / "prediction.json")
    labels = proof["labels"]
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN"
            or proof["status"] != "PREDICTIONS_FROZEN" or proof["code_commit"] != rt["code_commit"]
            or tuple(proof["readouts"]) != READOUTS or len(set(labels)) != TOTAL+1
            or proof["source_truth_reads"] != 0 or proof["target_reads"] != 0):
        raise ValueError("Source truth needs the complete frozen prediction matrix and an independent CPU process")
    with np.load(root / "predictions.npz", allow_pickle=False) as data:
        ids, rx, day, decisions, nmse = (data[k] for k in ("ids", "rx", "day", "decisions", "nmse"))
    if (len(set(ids)) != PACKETS or decisions.shape != (TOTAL+1, len(READOUTS), PACKETS)
            or decisions.min() < 0 or decisions.max() >= 6 or nmse.shape != decisions.shape
            or not np.isfinite(nmse).all()):
        raise ValueError("Invalid frozen decisions")
    truth = source_truth(Path(rt["project"]), "wisig", ids, rx)
    hits = decisions == truth
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    cells = [np.flatnonzero((rx == r) & (day == d)) for r, d in sorted(set(zip(rx, day)))]
    draws = np.concatenate([rng.choice(cell, (4000, len(cell))) for cell in cells], axis=1)

    def aggregate(index):
        good = hits[index]
        records = dict(count=int(good.shape[0] * PACKETS), correct=dict(zip(READOUTS, good.sum((0, 2)).tolist())),
                       median_wave_nmse=dict(zip(READOUTS, np.median(nmse[index], axis=(0, 2)).tolist())))
        for c, b in ((1, 0), (2, 0), (2, 1)):
            first, second = good[:, c], good[:, b]
            delta = first.astype(np.int8) - second
            records[f"{READOUTS[c]}_vs_{READOUTS[b]}"] = dict(
                fixed=int((delta > 0).sum()), harmed=int((delta < 0).sum()), net=int(delta.sum()),
                gain_pp=float(100 * delta.mean()),
                ci95_pp=np.quantile(100 * delta.mean(0)[draws].mean(-1), [.025, .975]).tolist())
        return records

    cases = {label: aggregate([i]) for i, label in enumerate(labels)}
    families = {}
    for view, subset in (("original", range(1, ORIGINAL+1)), ("double_power", range(ORIGINAL+1, TOTAL+1))):
        families[view] = {"all": aggregate(list(subset))}
        for family in dict.fromkeys(labels[i].split("/")[0] for i in subset):
            families[view][family] = aggregate([i for i in subset if labels[i].split("/")[0] == family])
    by_group = {}
    for name, group in (("receiver", rx), ("day", day), ("tx", truth)):
        by_group[name] = {str(key): dict(count=int((group == key).sum()),
            correct={label: dict(zip(READOUTS, hits[i][:, group == key].sum(-1).tolist()))
                     for i, label in enumerate(labels)}) for key in np.unique(group)}
    write(root / "scores.json", dict(status="SOURCE_SCORED", dataset="WiSig", truth_last=True, packets=PACKETS,
          target_reads=0, cases=cases, families=families, by_group=by_group))
    print("CPU_TRUTH_LAST_SCORED", TOTAL + 1, PACKETS, flush=True)


def dispatch(runtime, rt):
    root = Path(rt["run_root"])
    root.mkdir()
    write(root / "state.json", dict(status="RUNNING", target_reads=0))
    try:
        for stage in ("predict", "score"):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rt["gpu"]) if stage == "predict" else "",
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            with (root / f"{stage}.log").open("x") as out:
                subprocess.run([rt["python"], "-u", "-m", rt["runner"], stage, str(runtime)],
                               env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
            if stage == "predict":
                write(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0), exclusive=False)
        write(root / "state.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0), exclusive=False)
    except (OSError, subprocess.SubprocessError) as error:
        write(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(error), target_reads=0), exclusive=False)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dispatch", "predict", "score"))
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.stage == "dispatch":
        dispatch(args.runtime, rt)
    elif args.stage == "predict":
        predict(rt)
    else:
        score(rt)


if __name__ == "__main__":
    main()
