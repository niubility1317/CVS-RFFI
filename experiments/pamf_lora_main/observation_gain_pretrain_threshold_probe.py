"""Diagnose learned per-packet timing versus source-U simulation and source-V correlation peaks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor
from . import observation_gain_clean_source as protocol
from . import observation_gain_train as simulator
from .observation_gain import load_observation_restorer, rms

RUN = "20261206-diagnostic-pretrain-threshold-lora-wisig-s2026120541-r81"
PARENT = "20261206-phase1-timing-gradient-lora-wisig-s2026120541-r70"
POOL = "20261206-phase1-expanded-source-lora-wisig-s2026120541-r60"
MODULE = "experiments.pamf_lora_main.observation_gain_pretrain_threshold_probe"
read, write, atomic, shared = protocol.read, protocol.write, protocol.atomic, protocol.shared
SCENES = ("practical_low_suburban", "practical_low_urban")
BALANCED = "20261206-phase1-timing-pretrain-lora-wisig-s2026120541-r79"


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    if rt["run_id"] != RUN or root != project / "runs" / RUN:
        raise ValueError("Expected the immutable source-distribution diagnostic")
    parent = project / "releases" / f"{PARENT}-release" / "runtime.json"
    parent_rt, _, parent_root, cfg = protocol.spec(parent)
    if parent_rt["run_id"] != PARENT or read(parent_root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected the frozen source-only parent")
    if read(project / "runs" / POOL / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected the frozen same-side source pool")
    balanced = project / "runs" / BALANCED
    if read(balanced / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected the independently frozen balanced timing run")
    return rt, project, root, parent_rt, parent_root, cfg


def packet_metrics(clean, observed):
    if clean.shape != observed.shape or clean.ndim != 2 or not clean.is_complex():
        raise ValueError("Expected matched complex native IQ packets")
    if not bool(clean.isfinite().all() and observed.isfinite().all()):
        raise FloatingPointError("Non-finite IQ packet")
    eps = 1e-12
    clean_power = clean.abs().square().mean(-1).clamp_min(eps)
    observed_power = observed.abs().square().mean(-1).clamp_min(eps)
    gain = (observed_power / clean_power).sqrt()
    corr = (clean.conj() * observed).mean(-1).abs() / (clean_power * observed_power).sqrt()
    clean_spectrum = torch.fft.fft(clean, dim=-1).abs().square()
    observed_spectrum = torch.fft.fft(observed, dim=-1).abs().square()
    spectral = (clean_spectrum * observed_spectrum).sum(-1) / (
        clean_spectrum.square().sum(-1).clamp_min(eps).sqrt() *
        observed_spectrum.square().sum(-1).clamp_min(eps).sqrt())
    # Circular correlation is a descriptor, not the deployed reflected-boundary operator.
    cross = torch.fft.ifft(torch.fft.fft(observed, dim=-1) *
                           torch.fft.fft(clean, dim=-1).conj(), dim=-1).abs()
    shifts = torch.arange(-24, 25, device=clean.device)
    window = cross[:, shifts.remainder(clean.shape[-1])]
    peak, index = window.max(-1)
    aligned = peak / (clean_power * observed_power).sqrt() / clean.shape[-1]
    return torch.stack((gain, corr.clamp(0, 1), spectral.clamp(0, 1), aligned.clamp(0, 1),
                        shifts[index].to(clean.real.dtype), clean_power.sqrt(), observed_power.sqrt()), dim=-1)


def summaries(values):
    q = torch.quantile(values, torch.tensor([.1, .5, .9]), dim=0)
    return {name: q[:, i].tolist() for i, name in enumerate(("rms_gain", "complex_coherence", "spectral_power_cosine", "bounded_lag_coherence",
                "selected_lag", "clean_rms", "observed_rms"))}


def timing_summary(prediction, reference):
    if prediction.ndim != 1 or prediction.shape != reference.shape:
        raise ValueError("Expected matched timing vectors")
    if len(prediction) == 0:
        return {"n": 0}
    q = torch.tensor([.1, .5, .9])
    return {"n": len(prediction), "predicted_at_least_12_count": int((prediction >= 12).sum()),
            "reference_at_least_12_count": int((reference >= 12).sum()),
            "binary_agreement_count": int(((prediction >= 12) == (reference >= 12)).sum()),
            "predicted_lag_q10_q50_q90": torch.quantile(prediction, q).tolist(),
            "absolute_gap_q10_q50_q90": torch.quantile((prediction - reference).abs(), q).tolist()}


def deployed_delay(model, iq, threshold_override=None):
    timing = model.timing(iq / rms(iq))
    threshold = model.config.get("timing_hard_threshold") if threshold_override is None else threshold_override
    gate = timing.gate if threshold is None else (timing.gate >= threshold).to(timing.gate.dtype)
    return gate[:, 0] * 24.


@torch.no_grad()
def diagnose(runtime, side):
    rt, project, root, parent_rt, parent_root, cfg = spec(runtime)
    torch.set_num_threads(2)
    _, legal_ids, _ = shared.source_access(rt, project, side)
    pool = project / "runs" / POOL / side
    with np.load(pool / "expanded_selection.npz", allow_pickle=False) as selected:
        u_ids, u_rx, scenes, causal = (selected[k].copy() for k in ("fit_ids", "fit_rx", "scenes", "causal"))
    if len(u_ids) != 12800 or not np.isin(u_ids, legal_ids).all():
        raise ValueError("Same-side legal source-U pool mismatch")
    data = torch.load(str(pool / "expanded_pairs.pt"), weights_only=True, mmap=True, map_location="cpu")
    v_ids, v_rx, _, _, *_ = protocol.frozen(parent_rt, project, parent_root, cfg, side)
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    idx = np.flatnonzero(np.isin(all_ids, v_ids))
    if not np.array_equal(all_ids[idx], v_ids):
        raise ValueError("Source-V panel order differs from frozen parent")
    v_rows = tensor(idx.astype(np.int64, copy=False), "cpu")
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    contract = shared.overlap.v_contract(rt, side, all_ids)
    clean_v = shared.overlap.load_scene(cache / "clean.pt", contract, "clean", "cpu").received[v_rows]
    rng = np.random.default_rng(2026120563)
    models = {
        "r70_project_conflict": load_observation_restorer(parent_root / side / "project_conflict" / "model.pt"),
        "r79_pretrain_joint": load_observation_restorer(project / "runs" / BALANCED / side / "pretrain_joint" / "model.pt"),
        "r79_pretrain_frozen": load_observation_restorer(project / "runs" / BALANCED / side / "pretrain_frozen" / "model.pt"),
    }
    result = {}
    for scene in SCENES:
        eligible = scenes == simulator.SCENES.index(scene)
        chosen = np.concatenate([rng.choice(np.flatnonzero(eligible & (u_rx == rx)), 120, replace=False)
                                 for rx in np.unique(u_rx)])
        if len(chosen) != len(v_ids):
            raise ValueError("Expected balanced 600-packet panels on both source roles")
        u_rows = tensor(chosen.astype(np.int64, copy=False), "cpu")
        raw_u = data["clean"][u_rows]
        obs_u = data["observed"][u_rows, 0]
        signal_u = data["signal"][u_rows]
        noise_u = data["noise"][u_rows, 0]
        obs_v = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu").received[v_rows]
        u = packet_metrics(raw_u, obs_u)
        v = packet_metrics(clean_v, obs_v)
        noise_fraction = (noise_u.abs().square().mean(-1) / signal_u.abs().square().mean(-1).clamp_min(1e-12)).sqrt()
        split_causal = torch.as_tensor(causal[chosen].tolist(), dtype=torch.bool)
        u_reference = split_causal.to(torch.float32) * 24.
        reliable = v[:, 3] >= .5
        timing_models = {}
        for name, model in models.items():
            if not model.config.get("spectral_timing", False):
                raise ValueError("Expected frozen spectral timing model")
            thresholds = (None,) if name == "r70_project_conflict" else (.5, .75, .9)
            for threshold in thresholds:
                u_pred = torch.cat([deployed_delay(model, batch, threshold) for batch in obs_u.split(32)])
                v_pred = torch.cat([deployed_delay(model, batch, threshold) for batch in obs_v.split(32)])
                key = name if threshold is None else f"{name}_threshold_{threshold:.2f}"
                timing_models[key] = {"u_undelayed": timing_summary(u_pred[~split_causal], u_reference[~split_causal]),
                                      "u_causal": timing_summary(u_pred[split_causal], u_reference[split_causal]),
                                      "v_peak_ge_05": timing_summary(v_pred[reliable], v[reliable, 4])}
        rows = {"timing_models": timing_models, "v_peak_ge_05_count": int(reliable.sum()),"source_u": summaries(u), "source_v": summaries(v),
                "source_u_undelayed": summaries(u[~split_causal]),
                "source_u_causal": summaries(u[split_causal]),
                "u_noise_signal_rms_q10_q50_q90": torch.quantile(noise_fraction, torch.tensor([.1, .5, .9])).tolist(),
                "u_causal_count": int(causal[chosen].sum()), "u_packets": len(chosen), "v_packets": len(v_ids)}
        result[scene] = rows
        print("HARD_TIMING_DIAGNOSED", side, scene, len(chosen), len(v_ids), flush=True)
    write(root / side / "timing-rates.json", dict(status="COMPLETE", source_role="U_and_V_IQ_only", data_mixed=False,
          truth_reads=0, target_reads=0, seed=2026120563, quantiles=[.1, .5, .9], results=result))


def child(runtime, root, side):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with (root / side / "diagnose.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-u", "-m", MODULE, "diagnose", str(runtime), side],
                                   env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("WORKER", side, process.pid, flush=True)
        if process.wait():
            raise RuntimeError(f"{side} source-distribution diagnostic failed")


def dispatch(runtime):
    rt, project, root, *_ = spec(runtime)
    root.mkdir()
    for side in shared.WIDTH:
        (root / side).mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(child, runtime, root, side) for side in shared.WIDTH]
            for job in jobs:
                job.result()
        for side in shared.WIDTH:
            result = read(root / side / "timing-rates.json")
            if result["status"] != "COMPLETE" or result["target_reads"] or result["truth_reads"]:
                raise ValueError("Incomplete source-only distribution output")
    except (OSError, ValueError, RuntimeError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    atomic(root / "state.json", dict(status="COMPLETE", target_reads=0, truth_reads=0))


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit
    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources")}
    project = PurePosixPath(rt["project"])
    rt.update(run_id=RUN, code_commit=release_commit(repo), runner=MODULE,
              run_root=str(project / "runs" / RUN), release_root=str(project / "releases" / f"{RUN}-release"))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("dispatch", "diagnose", "publish"):
        command = sub.add_parser(action)
        if action == "publish":
            for option in ("repo", "output", "context", "ssh-config"):
                command.add_argument("--" + option, type=Path, required=True)
        else:
            command.add_argument("runtime", type=Path)
            if action == "diagnose":
                command.add_argument("side", choices=tuple(shared.WIDTH))
    options = vars(parser.parse_args())
    action = options.pop("action")
    dict(dispatch=dispatch, diagnose=diagnose, publish=publish)[action](**options)
