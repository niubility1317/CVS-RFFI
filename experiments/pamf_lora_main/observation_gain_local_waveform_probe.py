"""Compare held-out source-U simulated noise estimates of frozen restorers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch

from . import observation_gain_clean_source as protocol
from .observation_gain import load_observation_restorer
from .observation_gain_train import simulate_packet, restoration_target

RUN = "20261206-diagnostic-local-waveform-lora-wisig-s2026120541-r93"
PARENT = "20261206-phase1-local-waveform-lora-wisig-s2026120541-r92"
BASE = "20261206-phase1-overlap-noise-lora-wisig-s2026120541-r83"
POOL = "20261206-phase1-expanded-source-lora-wisig-s2026120541-r60"
MODULE = "experiments.pamf_lora_main.observation_gain_local_waveform_probe"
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


def noise_errors(estimate, noise, signal):
    if estimate.shape != noise.shape or noise.shape != signal.shape or noise.ndim != 2 or not noise.is_complex():
        raise ValueError("Expected same-coordinate complex [batch,time] tensors")
    target = torch.fft.fft(noise, dim=-1, norm="ortho")
    residual = torch.fft.fft(estimate - noise, dim=-1, norm="ortho")
    spectrum = torch.fft.fft(signal, dim=-1, norm="ortho").abs().square()
    weight = spectrum / (spectrum + spectrum.mean(-1, keepdim=True)).clamp_min(1e-12)
    overlap = (weight * residual.abs().square()).sum(-1) / (weight * target.abs().square()).sum(-1).clamp_min(1e-12)
    shape = (len(noise), 8, noise.shape[-1] // 8)
    error_bands = torch.fft.fftshift(residual, dim=-1).reshape(shape).abs().square().mean(-1)
    noise_bands = torch.fft.fftshift(target, dim=-1).reshape(shape).abs().square().mean(-1).clamp_min(1e-12)
    return overlap, error_bands / noise_bands


def local_errors(estimate, reference):
    if estimate.shape != reference.shape or estimate.ndim != 2 or not estimate.is_complex() or estimate.shape[-1] % 128:
        raise ValueError("Expected matched native complex IQ with length divisible by 128")
    packet_power = reference.abs().square().mean(-1, keepdim=True).clamp_min(1e-12)
    terms = []
    for length in (32, 128):
        target = reference.unflatten(-1, (-1, length))
        delta = (estimate - reference).unflatten(-1, (-1, length))
        denominator = target.abs().square().mean(-1).clamp_min(packet_power * .1)
        terms.append((delta.abs().square().mean(-1) / denominator).mean(-1))
    return sum(terms) / len(terms)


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
        raise ValueError("Expected 60 own-side source-U physical packets held out from candidate training")
    packets = protocol.original.packets(source, held, side)
    models = {
        "r83_overlap100": load_observation_restorer(base_root / side / "overlap100" / "model.pt", "cuda"),
        "local025": load_observation_restorer(parent_root / side / "local025" / "model.pt", "cuda"),
        "local100": load_observation_restorer(parent_root / side / "local100" / "model.pt", "cuda"),
    }
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    smoke = shared.source_iq_tensor(packets[:2], "cuda")
    for model in models.values():
        output = model(smoke)
        logits = reader(output)
        if (output.shape != smoke.shape or not bool(output.isfinite().all()) or not bool(logits.isfinite().all()) or
                logits.shape != (2, shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side])):
            raise FloatingPointError("Invalid source-only real-checkpoint smoke")
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)
    result = {}
    for scene in SCENES:
        errors = {name: {"overlap": [], "bands": [], "nmse": [], "nmse_known": [], "matched": [], "matched_known": [], "local": [], "local_clean": [], "clean_preserved": []} for name in models}
        for start in range(0, len(held), shared.MICRO[side]):
            stop = min(start + shared.MICRO[side], len(held))
            samples = [simulate_packet(packet, row, rx, scene, pos % 2 == 1,
                                       *shared.NATIVE_RF_HZ[side], cfg["sampling"], split="oracle")
                       for pos, (packet, row, rx) in enumerate(
                           zip(packets[start:stop], held[start:stop], receivers[start:stop], strict=True), start)]
            clean, aligned, observed, signal, noise = zip(*samples, strict=True)
            clean, aligned, raw, signal, noise = (shared.source_iq_tensor(np.stack(x), "cuda")
                                                   for x in (clean, aligned, observed, signal, noise))
            raw, noise = raw[:, 0], noise[:, 0]
            causal = torch.tensor([pos % 2 == 1 for pos in range(start, stop)], device=raw.device)
            target = restoration_target(aligned, causal, observation_frame=True)
            clean_logits = reader(clean)
            if not bool(clean_logits.isfinite().all()):
                raise FloatingPointError("Nonfinite clean reader output")
            ref_labels = clean_logits.argmax(-1)
            target_power = target.abs().square().mean(-1).clamp_min(1e-12)
            for name, model in models.items():
                output = model._restore(raw)
                known = model._restore(raw, known_noise=noise)
                actual_logits, known_logits = reader(output.restored), reader(known.restored)
                if (not bool(actual_logits.isfinite().all() and known_logits.isfinite().all()) or
                        actual_logits.shape != clean_logits.shape or known_logits.shape != clean_logits.shape):
                    raise FloatingPointError("Invalid frozen reader output")
                matched = actual_logits.argmax(-1) == ref_labels
                matched_known = known_logits.argmax(-1) == ref_labels
                nmse = (output.restored - target).abs().square().mean(-1) / target_power
                nmse_known = (known.restored - target).abs().square().mean(-1) / target_power
                clean_restored = model(clean)
                clean_output_logits = reader(clean_restored)
                local = local_errors(output.restored, target)
                local_clean = local_errors(clean_restored, clean)
                if (clean_output_logits.shape != clean_logits.shape or
                        not bool(clean_output_logits.isfinite().all() and local.isfinite().all() and local_clean.isfinite().all())):
                    raise FloatingPointError("Invalid local diagnostic")
                errors[name]["local"].extend(local.cpu().tolist())
                errors[name]["local_clean"].extend(local_clean.cpu().tolist())
                errors[name]["clean_preserved"].extend((clean_output_logits.argmax(-1) == ref_labels).cpu().tolist())
                errors[name]["matched"].extend(matched.cpu().tolist())
                errors[name]["matched_known"].extend(matched_known.cpu().tolist())
                errors[name]["nmse"].extend(nmse.cpu().tolist())
                errors[name]["nmse_known"].extend(nmse_known.cpu().tolist())
                overlap, bands = noise_errors(output.stages[0].noise, noise, signal)
                if not bool(overlap.isfinite().all() and bands.isfinite().all() and
                            nmse.isfinite().all() and nmse_known.isfinite().all()):
                    raise FloatingPointError("Nonfinite simulated noise diagnostic")
                errors[name]["overlap"].extend(overlap.cpu().tolist())
                errors[name]["bands"].extend(bands.cpu().tolist())
        result[scene] = {}
        rng = np.random.default_rng(2026120684)
        cells = [np.flatnonzero(receivers == rx) for rx in np.unique(receivers)]
        draws = np.concatenate([rng.choice(cell, (1500, len(cell))) for cell in cells], axis=1)
        baseline = np.asarray(errors["r83_overlap100"]["overlap"])
        baseline_local = np.asarray(errors["r83_overlap100"]["local"])
        for name, values in errors.items():
            overlap = np.asarray(values["overlap"])
            difference = overlap - baseline
            local = np.asarray(values["local"])
            local_difference = local - baseline_local
            result[scene][name] = {
                "count": len(overlap),
                "overlap_relative_error_p10_p50_p90": np.quantile(overlap, [.1, .5, .9]).tolist(),
                "overlap_delta_vs_parent_median": float(np.median(difference)),
                "overlap_delta_vs_parent_median_ci95": np.quantile(np.median(difference[draws], axis=1), [.025, .975]).tolist(),
                "band_relative_error_median": np.median(np.asarray(values["bands"]), axis=0).tolist(),
                "local_error_median": float(np.median(local)),
                "local_delta_vs_parent_median": float(np.median(local_difference)),
                "local_delta_vs_parent_median_ci95": np.quantile(np.median(local_difference[draws], axis=1), [.025, .975]).tolist(),
                "clean_local_error_median": float(np.median(values["local_clean"])),
                "clean_input_decision_preserved": int(np.sum(values["clean_preserved"])),
                "output_nmse_median": float(np.median(values["nmse"])),
                "known_noise_output_nmse_median": float(np.median(values["nmse_known"])),
                "clean_decision_matches": int(np.sum(values["matched"])),
                "known_noise_clean_decision_matches": int(np.sum(values["matched_known"])),
                "known_noise_vs_learned_proxy": shared.count_delta(np.asarray(values["matched_known"], dtype=bool),
                                                                  np.asarray(values["matched"], dtype=bool)),
            }
        print("HELDOUT_LOCAL_DIAGNOSED", side, scene, len(held), flush=True)
    write(root / side / "local-diagnostic.json", dict(status="COMPLETE", source_role="held_out_U_IQ", proxy="agreement_with_clean_frozen_reader",
          source_truth_reads=0, target_reads=0, data_mixed=False, held_out_physical_packets=len(held), results=result))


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
            result = read(root / side / "local-diagnostic.json")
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
