"""Separate disturbance direction and dose on the registered source-V observations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from . import observation_gain_exact_source_v_probe as replay
from .observation_gain import load_observation_restorer

RUN = "20261206-diagnostic-source-v-noise-axes-lora-wisig-s2026120541-r106"
MODULE = "experiments.pamf_lora_main.observation_gain_noise_axes"
PARENT = replay.protocol.OPERATOR_PROBE_RUN
ARM = "forward_adjoint"
VIEWS = tuple(replay.protocol.original.VIEWS)
SOLVERS = {"fixed": (.7, 2), "strong": (12., 12)}
READOUTS = ("learned", "direction", "dose", "both")
MODES = ("raw", "noiseless_observation", *(f"{s}_{mode}" for s in SOLVERS for mode in READOUTS))
read, write, atomic, shared = replay.read, replay.write, replay.atomic, replay.shared


def spec(runtime):
    rt = read(runtime)
    project = Path(rt["project"])
    root = project / "runs" / RUN
    if rt["run_id"] != RUN or Path(rt["run_root"]) != root:
        raise ValueError("Expected the immutable source noise-axis diagnostic")
    parent_rt, _, parent, cfg = replay.protocol.spec(project / "releases" / f"{PARENT}-release" / "runtime.json")
    source_state = read(parent / "state.json")
    if (source_state.get("status"), source_state.get("truth_last"), source_state.get("target_reads")) != ("SOURCE_SCORED", True, 0):
        raise ValueError("Expected the registered same-side frozen R105 source results")
    return rt, project, root, parent_rt, parent, cfg


def packet_norm(wave):
    return torch.linalg.vector_norm(wave, dim=-1, keepdim=True)


def nonzero(value):
    return torch.where(value > 0, value, torch.ones_like(value))


def noise_interventions(estimate, exact):
    """Hold each stage's baseline estimate fixed when replacing one component."""
    learned_norm, exact_norm = packet_norm(estimate), packet_norm(exact)
    direction = torch.where(exact_norm > 0, exact * (learned_norm / nonzero(exact_norm)), estimate)
    dose = estimate * (exact_norm / nonzero(learned_norm))
    return direction, dose


def solver_readouts(model, raw, noise, clean):
    cfg = model.config
    original = cfg["solve_strength"], cfg["cg_steps"]
    if original != SOLVERS["fixed"]:
        raise ValueError("Expected original R105 solver settings")
    readouts, summaries = [], {}
    try:
        for name, (weight, steps) in SOLVERS.items():
            cfg.update(solve_strength=weight, cg_steps=steps)
            base = model._restore(raw)
            estimates = tuple(stage.noise for stage in base.stages)
            direction, dose = zip(*(noise_interventions(estimate, noise) for estimate in estimates), strict=True)
            readouts.append(base.restored)
            readouts.append(base.restored if clean else model._restore(raw, known_noise=direction).restored)
            readouts.append(model._restore(raw, known_noise=dose).restored)
            readouts.append(model._restore(raw, known_noise=noise).restored)
            raw_norm = nonzero(packet_norm(raw))
            truth_norm = packet_norm(noise)
            for j, estimate in enumerate(estimates, 1):
                estimated_norm = packet_norm(estimate)
                summaries[f"{name}_stage{j}_estimated_rms_ratio"] = (estimated_norm / raw_norm).flatten().tolist()
                summaries[f"{name}_stage{j}_zero_direction"] = (estimated_norm == 0).flatten().tolist()
                if not clean:
                    denominator = nonzero(estimated_norm * truth_norm)
                    cosine = (estimate.conj() * noise).real.sum(-1, keepdim=True) / denominator
                    summaries[f"{name}_stage{j}_cosine"] = cosine.clamp(-1., 1.).flatten().tolist()
            summaries["true_rms_ratio"] = (truth_norm / raw_norm).flatten().tolist()
    finally:
        cfg.update(solve_strength=original[0], cg_steps=original[1])
    return readouts, summaries


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, parent_rt, parent, cfg = spec(runtime)
    shared.prior.base.numerical_policy()
    source, source_ids, _ = shared.source_access(rt, project, side)
    model = load_observation_restorer(parent / side / ARM / "model.pt", "cuda")
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)

    def classify(wave):
        logits = reader(wave)
        expected = (len(wave), shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side])
        if logits.shape != expected or not bool(logits.isfinite().all()):
            raise FloatingPointError("Invalid frozen reader output")
        return logits.argmax(-1).tolist()

    smoke = shared.source_iq_tensor(replay.protocol.original.packets(source, source_ids[:2], side), "cuda")
    outputs, _ = solver_readouts(model, smoke, torch.zeros_like(smoke), clean=True)
    for wave in outputs:
        classify(wave)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    ids, rx, day, original, _, controls = replay.protocol.frozen(parent_rt, project, parent, cfg, side)
    source_arm = list(replay.protocol.TRIALS[PARENT]).index(ARM)
    final = replay.protocol.READOUTS.index("final")
    old_raw = (*replay.protocol.original.CONTROLS, *replay.protocol.original.READOUTS).index("raw")
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    observed_rows = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[observed_rows], ids):
        raise ValueError("R105 and the original source observations have different physical row order")
    indices = replay.tensor(observed_rows, "cpu")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    clean, render = replay.replay_inputs(project, side, ids, rx, day)
    decisions, diagnostics = [], {}
    batch = shared.prior.stage.BATCH[side]
    for i, scene in enumerate(VIEWS):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        observed = frame.received[indices]
        if scene == "clean":
            received, signal = clean, clean
        else:
            received, signal = map(np.stack, zip(*(render(j, scene) for j in range(len(ids))), strict=True))
        if not torch.equal(shared.source_iq_tensor(received, "cpu"), observed):
            raise ValueError("Noise-axis inputs must exactly reproduce the registered source V waveforms")
        noiseless = shared.source_iq_tensor(signal, "cpu")
        chunks, stats = [], {}
        for raw, signal_part in zip(observed.split(batch), noiseless.split(batch), strict=True):
            raw, signal_part = raw.cuda(), signal_part.cuda()
            waves, summary = solver_readouts(model, raw, raw - signal_part, scene == "clean")
            chunks.append([classify(wave) for wave in (raw, signal_part, *waves)])
            for key, values in summary.items():
                stats.setdefault(key, []).extend(values)
        candidate = np.concatenate(chunks, axis=-1).astype(np.int16)
        if not np.array_equal(candidate[0], controls[i, old_raw]) or not np.array_equal(candidate[2], original[i, source_arm, final]):
            raise ValueError("Raw or unmodified R105 decisions did not match the frozen originals")
        decisions.append(candidate)
        diagnostics[scene] = {key: int(np.sum(values)) if key.endswith("_zero_direction")
                              else np.quantile(values, [.1, .5, .9]).tolist() for key, values in stats.items()}
        print("SOURCE_NOISE_AXES_PREDICTED", side, scene, len(ids), flush=True)

    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(decisions))
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", count=len(ids), code_commit=rt["code_commit"],
          parent=PARENT, arm=ARM, cases=list(VIEWS), modes=list(MODES), exact_observed_replay=True,
          source_truth_reads=0, target_reads=0, diagnostics=diagnostics))


def frozen(rt, root, cfg, side):
    folder = root / side
    count = cfg["source_screen"]["validation_per_receiver"] * 5
    proof = read(folder / "prediction.json")
    expected = dict(status="PREDICTIONS_FROZEN", count=count, code_commit=rt["code_commit"], parent=PARENT, arm=ARM,
                    cases=list(VIEWS), modes=list(MODES), exact_observed_replay=True, source_truth_reads=0, target_reads=0)
    if any(proof.get(k) != value for k, value in expected.items()):
        raise ValueError("Incomplete frozen noise-axis metadata")
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions = (saved[k] for k in ("ids", "rx", "day", "decisions"))
    if decisions.shape != (len(VIEWS), len(MODES), count):
        raise ValueError("Incomplete frozen noise-axis predictions")
    return ids, rx, day, decisions


def source_axis_scores(truth, rx, decisions, controls, cfg):
    screen = cfg["source_screen"]
    rng = np.random.default_rng(screen["bootstrap_seed"])
    cells = [np.flatnonzero(rx == label) for label in np.unique(rx)]
    draws = np.concatenate([rng.choice(cell, (screen["draws"], len(cell))) for cell in cells], axis=1)
    modes = (*replay.protocol.original.CONTROLS, *replay.protocol.original.READOUTS)
    eligible = replay.protocol.original.CONTROLS[:-1]
    results = {}
    for i, scene in enumerate(VIEWS):
        strong = max(eligible, key=lambda k: int((controls[i, modes.index(k)] == truth).sum()))
        hits = dict(zip(MODES, decisions[i] == truth, strict=True))
        hits["strongest_control"] = controls[i, modes.index(strong)] == truth
        scene_result = dict(control=strong, counts={k: int(v.sum()) for k, v in hits.items()}, solver={})
        for setting in SOLVERS:
            group = {mode: hits[f"{setting}_{mode}"] for mode in READOUTS}
            group.update(raw=hits["raw"], strongest_control=hits["strongest_control"])
            contrasts = (("direction", "learned"), ("dose", "learned"), ("both", "learned"),
                         ("both", "direction"), ("both", "dose"), ("both", "strongest_control"),
                         ("direction", "dose"), ("learned", "raw"))
            report = {}
            for arm, reference in contrasts:
                a, b = group[arm], group[reference]
                delta = a.astype(np.int8) - b.astype(np.int8)
                report[f"{arm}_vs_{reference}"] = {**shared.count_delta(a, b),
                    "ci95_pp": np.quantile(delta[draws].mean(-1) * 100, [.025, .975]).tolist()}
            interaction = group["both"].astype(np.int8) - group["direction"] - group["dose"] + group["learned"]
            report["direction_by_dose_interaction"] = dict(delta_pp=float(interaction.mean() * 100),
                ci95_pp=np.quantile(interaction[draws].mean(-1) * 100, [.025, .975]).tolist())
            scene_result["solver"][setting] = report
        results[scene] = scene_result
    return results


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, parent_rt, parent, cfg = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Source truth requires both completed prediction panels")
    matrices = {side: frozen(rt, root, cfg, side) for side in shared.WIDTH}
    for side, (ids, rx, day, decisions) in matrices.items():
        before = replay.protocol.frozen(parent_rt, project, parent, cfg, side)
        if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), before[:3], strict=True)):
            raise ValueError("Frozen R106 predictions differ from the R105 physical panel")
        truth = source_truth(project, side, ids, rx)
        results = source_axis_scores(truth, rx, decisions, before[-1], cfg)
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0,
              physical_packets=len(ids), results=results))


def dispatch(runtime):
    rt, _, root, _, _, cfg = spec(runtime)
    if set(rt["gpus"]) != set(shared.WIDTH) or len(set(rt["gpus"].values())) != 2:
        raise ValueError("Expected distinct allocated GPUs for the two sides")
    root.mkdir()
    for side in rt["gpus"]:
        (root / side).mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(replay.child, runtime, root, "predict", side, gpu, module=MODULE)
                    for side, gpu in rt["gpus"].items()]
            for job in jobs:
                job.result()
        for side in rt["gpus"]:
            frozen(rt, root, cfg, side)
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
        replay.child(runtime, root, "score", module=MODULE)
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    atomic(root / "state.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0))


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
