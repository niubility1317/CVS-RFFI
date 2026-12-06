"""Intervene on bounded real gains at fixed learned noise direction in source simulation."""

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

RUN = "20261206-diagnostic-projected-gain-oracle-lora-wisig-s2026120541-r97"
PARENT = "20261206-phase1-normal-equation-noise-lora-wisig-s2026120541-r95"
BASE = "20261206-phase1-local-waveform-lora-wisig-s2026120541-r92"
POOL = "20261206-phase1-expanded-source-lora-wisig-s2026120541-r60"
MODULE = "experiments.pamf_lora_main.observation_gain_projected_oracle_probe"
read, write, atomic, shared = protocol.read, protocol.write, protocol.atomic, protocol.shared
SCENES = ("practical_low_suburban", "practical_low_urban")
MODES = ("learned", "fit_scalar", "fit_bands", "true_direction_equal_rms", "true_noise")
BANDS = 8
SWEEPS = 16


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


def rms_power(waves):
    return waves.abs().square().mean(-1)


def optimal_scalar(direction, target):
    """Best signed real scalar in [-1, 1] for the specified projected vectors."""
    numerator = (direction.conj() * target).real.mean(-1)
    return (numerator / rms_power(direction).clamp_min(1e-12)).clamp(-1., 1.)


def fit_bounded_bands(projected, target, initial):
    """Minimize projected error by cyclic coordinate updates from the scalar solution."""
    # Each [batch, band, time] basis uses fixed disjoint frequency support before projection.
    basis = projected.transpose(0, 1)
    gram = (basis.conj() @ basis.transpose(-1, -2)).real / target.shape[-1]
    diag = gram.diagonal(dim1=-2, dim2=-1)
    rhs = (basis.conj() * target[:, None]).real.mean(-1)
    gain = initial[:, None].expand_as(rhs).clone()
    residual = rhs - (gram * gain[:, None]).sum(-1)
    for _ in range(SWEEPS):
        for band in range(len(projected)):
            update = gain[:, band] + residual[:, band] / diag[:, band].clamp_min(1e-12)
            update = torch.where(diag[:, band] > 1e-12, update.clamp(-1., 1.), gain[:, band])
            step = update - gain[:, band]
            gain[:, band] = update
            residual = residual - gram[:, :, band] * step[:, None]
    return gain


def band_components(direction):
    length = direction.shape[-1]
    bins = torch.arange(length, device=direction.device)
    bands = torch.div(bins * BANDS, length, rounding_mode="floor")
    masks = (torch.arange(BANDS, device=direction.device)[:, None] == bands).unsqueeze(1)
    spectrum = torch.fft.fftshift(torch.fft.fft(direction, norm="ortho"), dim=-1)
    return torch.fft.ifft(torch.fft.ifftshift(spectrum.unsqueeze(0) * masks, dim=-1), norm="ortho")


def forward_intervention(model, raw, known_noise, mode):
    """Change both stage writes; each second stage recomputes its own proposal."""
    if mode not in MODES:
        raise ValueError("Unknown diagnostic intervention")
    actions = []
    receive_action = model.receive_action
    noise_head = model.stage.noise
    scale = rms(raw)
    known = known_noise / scale
    precision = observation_precision(raw / scale, **model.config["precision"])
    measures = []

    def record(*args, **kwargs):
        action = receive_action(*args, **kwargs)
        actions.append(action)
        return action

    def intervene(*args, **kwargs):
        direction, estimate = noise_head(*args, **kwargs)
        if len(actions) != 1:
            raise ValueError("Expected one fixed receive action throughout the solve")
        action = actions[0]

        def project(wave):
            return action.adjoint(apply_precision(wave, precision))

        projected_true = project(known)
        projected_estimate = project(estimate)
        if mode == "true_noise":
            edit = known
        elif mode == "true_direction_equal_rms":
            truth_rms = rms_power(projected_true).sqrt()
            predicted_rms = rms_power(projected_estimate).sqrt()
            edit = known * (predicted_rms / truth_rms.clamp_min(1e-8)).unsqueeze(-1)
        elif mode in ("fit_scalar", "fit_bands"):
            scalar = optimal_scalar(project(direction), projected_true)
            if mode == "fit_scalar":
                edit = scalar[:, None] * direction
            else:
                components = band_components(direction)
                gains = fit_bounded_bands(project(components), projected_true, scalar)
                edit = (gains.T.unsqueeze(-1) * components).sum(0)
        else:
            edit = estimate
        projected_edit = project(edit)
        denominator = rms_power(projected_true).clamp_min(1e-8)
        measures.append(torch.stack((rms_power(projected_edit - projected_true) / denominator,
                                     rms_power(projected_edit).sqrt() / denominator.sqrt(),
                                     rms_power(projected_estimate - projected_true) / denominator), dim=-1))
        return direction, edit

    with (patch.object(model, "receive_action", side_effect=record),
          patch.object(model.stage, "noise", side_effect=intervene)):
        output = model._restore(raw).restored
    if len(measures) != 2:
        raise ValueError("Both stages must run the same observation intervention")
    return output, torch.stack(measures, dim=1)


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
    models = {"r92_local025": load_observation_restorer(base_root / side / "local025" / "model.pt", "cuda"),
              **{arm: load_observation_restorer(parent_root / side / arm / "model.pt", "cuda")
                 for arm in ("adjoint025", "adjoint100")}}
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    n_classes = shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]

    def classify(wave):
        logits = reader(wave)
        if logits.shape != (len(wave), n_classes) or not bool(logits.isfinite().all()):
            raise FloatingPointError("Invalid frozen reader decision")
        return logits.argmax(-1)

    smoke = shared.source_iq_tensor(packets[:2], "cuda")
    smoke_noise = smoke * .02
    for model in models.values():
        learned, _ = forward_intervention(model, smoke, smoke_noise, "learned")
        torch.testing.assert_close(learned, model(smoke), rtol=0., atol=0.)
        for mode in MODES:
            wave, stage = forward_intervention(model, smoke, smoke_noise, mode)
            classify(wave)
            if not bool(stage.isfinite().all()):
                raise FloatingPointError("Nonfinite smoke intervention")
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)
    rng = np.random.default_rng(2026120684)
    cells = [np.flatnonzero(receivers == rx) for rx in np.unique(receivers)]
    draws = np.concatenate([rng.choice(cell, (1500, len(cell))) for cell in cells], axis=1)
    results = {}
    for scene in SCENES:
        stats = {arm: {mode: [] for mode in MODES} for arm in models}
        hits = {arm: {mode: [] for mode in MODES} for arm in models}
        raw_hits = []
        for lo in range(0, len(held), shared.MICRO[side]):
            hi = min(lo + shared.MICRO[side], len(held))
            samples = [simulate_packet(packet, row, rx, scene, i % 2 == 1, *shared.NATIVE_RF_HZ[side],
                                       cfg["sampling"], split="oracle")
                       for i, (packet, row, rx) in enumerate(zip(packets[lo:hi], held[lo:hi],
                                                                receivers[lo:hi], strict=True), lo)]
            clean, _, raw, _, noise = zip(*samples, strict=True)
            clean, raw, noise = (shared.source_iq_tensor(np.stack(value), "cuda") for value in (clean, raw, noise))
            raw, noise = raw[:, 0], noise[:, 0]
            clean_pred = classify(clean)
            raw_hits.extend((classify(raw) == clean_pred).tolist())
            for arm, model in models.items():
                for mode in MODES:
                    wave, stage = forward_intervention(model, raw, noise, mode)
                    if not bool(stage.isfinite().all()):
                        raise FloatingPointError("Nonfinite simulated intervention")
                    stats[arm][mode].extend(stage.tolist())
                    hits[arm][mode].extend((classify(wave) == clean_pred).tolist())
        results[scene] = dict(raw_matches=int(np.sum(raw_hits)), arms={})
        for arm in models:
            arm_results = {}
            learned_hits = np.asarray(hits[arm]["learned"], dtype=bool)
            learned_error = np.asarray(stats[arm]["learned"])[:, :, 0]
            for mode in MODES:
                decisions = np.asarray(hits[arm][mode], dtype=bool)
                delta = decisions.astype(np.int8) - learned_hits.astype(np.int8)
                values = np.asarray(stats[arm][mode])
                error_delta = values[:, :, 0] - learned_error
                local_error_delta = values[:, :, 0] - values[:, :, 2]
                arm_results[mode] = dict(matches=int(decisions.sum()), paired=shared.count_delta(decisions, learned_hits),
                    paired_match_delta_ci95_pp=np.quantile(delta[draws].mean(axis=1) * 100, [.025, .975]).tolist(),
                    stage_medians=np.median(values, axis=0).tolist(), stage_error_delta=np.median(error_delta, axis=0).tolist(),
                    stage_same_state_error_delta=np.median(local_error_delta, axis=0).tolist())
            results[scene]["arms"][arm] = arm_results
        print("HELDOUT_PROJECTED_GAIN_DIAGNOSED", side, scene, len(held), flush=True)
    write(root / side / "projected-gain-oracle.json", dict(status="COMPLETE", source_role="held_out_U_IQ",
          source_truth_reads=0, target_reads=0, proxy="agreement_with_clean_frozen_reader",
          held_out_physical_packets=len(held), band_count=BANDS, band_sweeps=SWEEPS,
          columns=["relative_projected_noise_error", "projected_rms_over_truth_rms", "same_state_learned_error"], results=results))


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
            result = read(root / side / "projected-gain-oracle.json")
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
