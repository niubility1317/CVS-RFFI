"""Measure held-out noise correction with one common frozen receive action per packet."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import observation_gain_clean_source as protocol
from .observation_gain import load_observation_restorer, rms
from .observation_gain_train import simulate_packet
from .shared_iq_restorer import apply_precision, observation_precision

RUN = "20261206-diagnostic-normal-equation-lora-wisig-s2026120541-r96"
PARENT = "20261206-phase1-normal-equation-noise-lora-wisig-s2026120541-r95"
BASE = "20261206-phase1-local-waveform-lora-wisig-s2026120541-r92"
POOL = "20261206-phase1-expanded-source-lora-wisig-s2026120541-r60"
MODULE = "experiments.pamf_lora_main.observation_gain_normal_equation_probe"
read, write, atomic, shared = protocol.read, protocol.write, protocol.atomic, protocol.shared
SCENES = ("practical_low_suburban", "practical_low_urban")


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    if rt["run_id"] != RUN or root != project / "runs" / RUN:
        raise ValueError("Expected the registered immutable source noise diagnostic")
    parent_rt, _, parent_root, cfg = protocol.spec(project / "releases" / f"{PARENT}-release" / "runtime.json")
    base_rt, _, base_root, base_cfg = protocol.spec(project / "releases" / f"{BASE}-release" / "runtime.json")
    for run in (PARENT, BASE, POOL):
        state = read(project / "runs" / run / "state.json")
        if state.get("status") != "SOURCE_SCORED" or state.get("target_reads") != 0:
            raise ValueError("Expected frozen source-only parent and source pool")
    return rt, project, root, parent_rt, parent_root, cfg, base_rt, base_root, base_cfg


def projection_metrics(predicted, true, signal):
    """Error, signed dose, and coherent signal leakage in the projected coordinates."""
    error = predicted - true
    noise_power = true.abs().square().mean(-1).clamp_min(1e-8)
    signal_power = signal.abs().square().mean(-1).clamp_min(1e-8)
    normalized_error = error.abs().square().mean(-1) / noise_power
    dose = (predicted.conj() * true).real.mean(-1) / noise_power
    leakage = (signal.conj() * error).mean(-1).abs() / signal_power
    return torch.stack((normalized_error, dose, leakage), dim=-1)


@torch.no_grad()
def diagnose(runtime, side):
    rt, project, root, parent_rt, parent_root, cfg, base_rt, base_root, base_cfg = spec(runtime)
    protocol.verify_weights(parent_root, side, parent_rt, cfg)
    protocol.verify_weights(base_root, side, base_rt, base_cfg)
    shared.prior.base.numerical_policy()
    release_code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(release_code))
    from leo_practical import channel
    if Path(channel.__file__).resolve().parents[1] != release_code:
        raise ValueError("Expected the registered source simulator")
    source, legal_ids, _ = shared.source_access(rt, project, side)
    with np.load(project / "runs" / protocol.FIT_REF / side / "source-selection.npz", allow_pickle=False) as selected:
        held, receivers = selected["oracle_ids"].copy(), selected["oracle_rx"].copy()
    with np.load(project / "runs" / POOL / side / "expanded_selection.npz", allow_pickle=False) as selected:
        train_ids = selected["fit_ids"].copy()
    if len(held) != 60 or not np.isin(held, legal_ids).all() or np.intersect1d(held, train_ids).size:
        raise ValueError("Expected 60 own-side source-U physical packets outside the training pool")
    packets = protocol.original.packets(source, held, side)
    baseline = load_observation_restorer(base_root / side / "local025" / "model.pt", "cuda")
    candidates = {arm: load_observation_restorer(parent_root / side / arm / "model.pt", "cuda")
                  for arm in ("adjoint025", "adjoint100")}
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    names = ("r92_local025", *candidates)

    def measure(raw, actual_noise, signal):
        seen = []
        original = baseline.receive_action

        def capture(*args, **kwargs):
            action = original(*args, **kwargs)
            seen.append(action)
            return action

        with patch.object(baseline, "receive_action", side_effect=capture):
            reference = baseline._restore(raw)
        if len(seen) != 1:
            raise ValueError("Expected one baseline action reused in both stages")
        scale = rms(raw)
        precision = observation_precision(raw / scale, **baseline.config["precision"])

        def project(wave):
            return seen[0].adjoint(apply_precision(wave / scale, precision))

        expected, projected_signal = project(actual_noise), project(signal)
        outputs = {names[0]: reference, **{name: model._restore(raw) for name, model in candidates.items()}}
        measurements = {}
        for name, output in outputs.items():
            metrics = torch.stack([projection_metrics(project(stage.noise), expected, projected_signal)
                                   for stage in output.stages], dim=1)
            logits = reader(output.restored)
            n_classes = shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]
            if (logits.shape != (len(raw), n_classes) or not bool(logits.isfinite().all())
                    or not bool(metrics.isfinite().all())):
                raise FloatingPointError("Invalid held-out metrics or frozen-reader outputs")
            measurements[name] = metrics.tolist(), logits.argmax(-1)
        return measurements

    smoke = shared.source_iq_tensor(packets[:2], "cuda")
    measure(smoke, torch.zeros_like(smoke), smoke)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)
    rng = np.random.default_rng(2026120684)
    cells = [np.flatnonzero(receivers == rx) for rx in np.unique(receivers)]
    draws = np.concatenate([rng.choice(cell, (1500, len(cell))) for cell in cells], axis=1)
    result = {}
    for scene in SCENES:
        records = {name: [] for name in names}
        agreement = {name: [] for name in names}
        for start in range(0, len(held), shared.MICRO[side]):
            stop = min(start + shared.MICRO[side], len(held))
            samples = [simulate_packet(packet, row, rx, scene, i % 2 == 1, *shared.NATIVE_RF_HZ[side],
                                       cfg["sampling"], split="oracle")
                       for i, (packet, row, rx) in enumerate(zip(packets[start:stop], held[start:stop],
                                                                receivers[start:stop], strict=True), start)]
            clean, _, raw, signal, noise = zip(*samples, strict=True)
            clean, raw, signal, noise = (shared.source_iq_tensor(np.stack(value), "cuda")
                                         for value in (clean, raw, signal, noise))
            clean_logits = reader(clean)
            if not bool(clean_logits.isfinite().all()):
                raise FloatingPointError("Invalid clean-reader scores")
            clean_pred = clean_logits.argmax(-1)
            for name, (metrics, prediction) in measure(raw[:, 0], noise[:, 0], signal).items():
                records[name].extend(metrics)
                agreement[name].extend((prediction == clean_pred).tolist())
        baseline_error = np.asarray(records[names[0]])[:, :, 0]
        result[scene] = {}
        for name, values in records.items():
            values = np.asarray(values)
            delta = values[:, :, 0] - baseline_error
            result[scene][name] = dict(count=len(values), stage_medians=np.median(values, axis=0).tolist(),
                stage_error_delta=np.median(delta, axis=0).tolist(),
                stage_error_delta_ci95=np.quantile(np.median(delta[draws], axis=1), [.025, .975], axis=0).T.tolist(),
                clean_decision_matches=int(np.sum(agreement[name])))
        print("HELDOUT_NORMAL_EQUATION_DIAGNOSED", side, scene, len(held), flush=True)
    write(root / side / "normal-equation.json", dict(status="COMPLETE", source_role="held_out_U_IQ",
          common_operator="r92 local025 precision and adjoint per observed packet", source_truth_reads=0, target_reads=0,
          proxy="agreement_with_clean_frozen_reader", held_out_physical_packets=len(held),
          columns=["relative_projected_noise_error", "signed_noise_dose", "residual_signal_leakage"], results=result))


def child(runtime, root, side, gpu):
    if shared.free_memory().get(gpu, 0) < shared.MIN_FREE_MIB[side]:
        raise RuntimeError("GPU below registered free-memory floor")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with (root / side / "diagnose.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-u", "-m", MODULE, "diagnose", str(runtime), side],
                                   env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("WORKER", side, process.pid, gpu, flush=True)
        if process.wait():
            raise RuntimeError(f"{side} source noise diagnostic failed")


def dispatch(runtime):
    rt, _, root, *_ = spec(runtime)
    if set(rt["gpus"]) != set(shared.WIDTH) or len(set(rt["gpus"].values())) != 2:
        raise ValueError("Expected one distinct registered GPU per side")
    root.mkdir()
    for side in rt["gpus"]:
        (root / side).mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(child, runtime, root, side, gpu) for side, gpu in rt["gpus"].items()]
            for job in jobs:
                job.result()
        for side in rt["gpus"]:
            result = read(root / side / "normal-equation.json")
            if result["status"] != "COMPLETE" or result["target_reads"] or result["source_truth_reads"]:
                raise ValueError("Incomplete source-only noise output")
    except (OSError, ValueError, RuntimeError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    atomic(root / "state.json", dict(status="COMPLETE", target_reads=0, source_truth_reads=0))


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit
    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources", "gpus")}
    project = PurePosixPath(rt["project"])
    rt.update(run_id=RUN, code_commit=release_commit(repo), runner=MODULE,
              run_root=str(project / "runs" / RUN), release_root=str(project / "releases" / f"{RUN}-release"))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("dispatch", "diagnose", "publish"):
        cli = sub.add_parser(action)
        if action == "publish":
            for option in ("repo", "output", "context", "ssh-config"):
                cli.add_argument("--" + option, type=Path, required=True)
        else:
            cli.add_argument("runtime", type=Path)
            if action == "diagnose":
                cli.add_argument("side", choices=tuple(shared.WIDTH))
    options = vars(parser.parse_args())
    action = options.pop("action")
    dict(dispatch=dispatch, diagnose=diagnose, publish=publish)[action](**options)
