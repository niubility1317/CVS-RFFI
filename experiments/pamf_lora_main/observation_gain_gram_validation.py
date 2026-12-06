"""Measure the calibrated normal operator on held-out source waveforms, without identity truth."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import sys

import numpy as np
import torch

from . import observation_gain_exact_source_v_action as exact
from .observation_gain import load_observation_restorer, rms
from .observation_gain_action_components import oracle_batch
from .observation_gain_train import weighted_probe_gram
from .shared_iq_restorer import observation_precision

replay = exact.replay
protocol = replay.protocol
read, write, atomic, shared = replay.read, replay.write, replay.atomic, replay.shared
RUN = "20261206-diagnostic-source-v-solver-gram-lora-wisig-s2026120541-r121"
MODULE = "experiments.pamf_lora_main.observation_gain_gram_validation"
MODELS = {"r118_adjoint": (protocol.GAIN_RESIDUAL_RUN, "rhs_adjoint"),
          **{arm: (protocol.SOLVE_GRAM_RUN, arm) for arm in ("gram_base", "gram_stronger")}}
VIEWS = tuple(exact.VIEWS)
METRICS = ("reference_energy_error", "probe_energy_error", "cross_error", "normal_gram_loss")
PROBE_SEED = 2026120721


def spec(runtime):
    rt = read(runtime)
    project = Path(rt["project"])
    root = project / "runs" / RUN
    if (rt["run_id"] != RUN or Path(rt["run_root"]) != root
            or Path(rt["release_root"]) != project / "releases" / f"{RUN}-release"):
        raise ValueError("Expected the immutable source normal-operator diagnostic")
    parents = {}
    for run, _ in MODELS.values():
        if run in parents:
            continue
        parent_runtime, _, parent, cfg = protocol.spec(project / "releases" / f"{run}-release" / "runtime.json")
        state = read(parent / "state.json")
        if (state["status"], state.get("truth_last"), state.get("target_reads")) != ("SOURCE_SCORED", True, 0):
            raise ValueError("Expected completed same-side source-only parent experiments")
        parents[run] = parent_runtime, parent, cfg
    return rt, project, root, parents


def gram_metrics(estimate, target):
    energy = target.diagonal(dim1=-2, dim2=-1)
    scale = (energy.unsqueeze(-1) * energy.unsqueeze(-2)).clamp_min(.01)
    squared = (estimate - target).square() / scale
    return torch.stack((squared[:, 0, 0].sqrt(), squared[:, 1, 1].sqrt(), squared[:, 0, 1].sqrt(),
                        squared.mean(dim=(-1, -2))), dim=-1)


def evaluate_batch(models, raw, canonical, probe, oracle):
    scale = torch.stack((rms(canonical), rms(probe)), dim=1)
    precision_cfg = next(iter(models.values())).config["precision"]
    precision = observation_precision(raw / rms(raw), **precision_cfg)
    source_response = torch.stack((oracle.apply(canonical), oracle.apply(probe)), dim=1)
    target = weighted_probe_gram(source_response, scale, precision)
    values = []
    for model in models.values():
        if model.config["precision"] != precision_cfg or model.band_reliability is not None:
            raise ValueError("The probe requires the same actual solve precision")
        result = model._restore(raw, reference=canonical, action_probe=probe)
        estimate = torch.stack((result.signal_prediction, result.probe_forward), dim=1)
        gram = weighted_probe_gram(estimate, scale, precision)
        values.append(gram_metrics(gram, target))
    return torch.stack(values)


def traced_batch(clean, raw, scene, render, device):
    entries = [exact.traced_packet(c, y, scene, draw)
               for c, y, draw in zip(clean, raw, render, strict=True)]
    _, actions, canonical, _ = zip(*entries, strict=True)
    clean_iq = shared.source_iq_tensor(np.asarray(canonical, dtype=np.complex64), device)
    return clean_iq, oracle_batch(actions)


def probe_panel(count, length, device):
    rng = np.random.default_rng(PROBE_SEED)
    sign = 2. * rng.integers(0, 2, (2, count, length), dtype=np.int8) - 1.
    return shared.source_iq_tensor(((sign[0] + 1j * sign[1]) / np.sqrt(2.)).astype(np.complex64), device)


def matched_panel(parents, project, side):
    panels = [protocol.frozen(runtime, project, folder, cfg, side)[:3] for runtime, folder, cfg in parents.values()]
    first, *rest = panels
    if any(not np.array_equal(x, y) for panel in rest for x, y in zip(first, panel, strict=True)):
        raise ValueError("R118 and R120 source physical IDs differ")
    subset = exact.panel(first[1])
    return tuple(field[subset] for field in first)


@torch.no_grad()
def measure(runtime, side):
    rt, project, root, parents = spec(runtime)
    release_code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(release_code))
    from leo_practical import channel

    if Path(channel.__file__).resolve().parents[1] != release_code:
        raise ValueError("Expected the registered exact source simulator")
    shared.prior.base.numerical_policy()
    source, source_ids, _ = shared.source_access(rt, project, side)
    models = {}
    for run in parents:
        parent_rt, folder, cfg = parents[run]
        protocol.verify_weights(folder, side, parent_rt, cfg)
    for name, (run, arm) in MODELS.items():
        models[name] = load_observation_restorer(parents[run][1] / side / arm / "model.pt", "cuda")

    smoke = shared.source_iq_tensor(protocol.original.packets(source, source_ids[:2], side), "cuda")
    smoke_iq = np.asarray(smoke.tolist(), dtype=np.complex64)
    canonical, oracle = traced_batch(smoke_iq, smoke_iq, "clean", (None,) * len(smoke), "cuda")
    trial = evaluate_batch(models, smoke, canonical, probe_panel(len(smoke), smoke.shape[-1], "cuda"), oracle)
    if not bool(trial.isfinite().all()):
        raise FloatingPointError("Nonfinite real-checkpoint normal-operator smoke")
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    ids, rx, day = matched_panel(parents, project, side)
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    rows = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[rows], ids):
        raise ValueError("Holdout panel order differs from the original observations")
    indices = replay.tensor(rows, "cpu")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    clean, render = replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    probes = probe_panel(len(ids), shared.WIDTH[side], "cuda")
    batch = shared.prior.stage.BATCH[side]
    diagnostics = []
    for scene in VIEWS:
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        raw = frame.received[indices]
        batches = []
        for start in range(0, len(ids), batch):
            stop = min(start + batch, len(ids))
            observed = raw[start:stop]
            received = np.asarray(observed.tolist(), dtype=np.complex64)
            draw = (lambda i=i: render(i, scene) for i in range(start, stop))
            canonical, oracle = traced_batch(clean[start:stop], received, scene, draw, "cuda")
            errors = evaluate_batch(models, observed.cuda(), canonical, probes[start:stop], oracle)
            if not bool(errors.isfinite().all()):
                raise FloatingPointError("Nonfinite held-out Gram error")
            batches.append(np.asarray(errors.tolist(), dtype=np.float32))
        diagnostics.append(np.concatenate(batches, axis=1))
        print("SOURCE_GRAM_MEASURED", side, scene, len(ids), flush=True)
    folder = root / side
    with (folder / "gram-errors.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, errors=np.stack(diagnostics))
    write(folder / "measurement.json", expected(rt))


def expected(rt):
    return dict(status="MEASUREMENTS_FROZEN", count=exact.COUNT, code_commit=rt["code_commit"],
                models=list(MODELS), cases=list(VIEWS), metrics=list(METRICS), probe_seed=PROBE_SEED,
                exact_observed_replay=True, source_truth_reads=0, target_reads=0)


def frozen(rt, root, side):
    folder = root / side
    if read(folder / "measurement.json") != expected(rt):
        raise ValueError("Incomplete frozen Gram measurement proof")
    with np.load(folder / "gram-errors.npz", allow_pickle=False) as saved:
        ids, rx, day, errors = (saved[k] for k in ("ids", "rx", "day", "errors"))
    if errors.shape != (len(VIEWS), len(MODELS), exact.COUNT, len(METRICS)) or not np.isfinite(errors).all():
        raise ValueError("Incomplete frozen Gram measurement matrix")
    return ids, rx, day, errors


def summarize(runtime):
    rt, project, root, parents = spec(runtime)
    if read(root / "state.json")["status"] != "MEASUREMENTS_FROZEN":
        raise ValueError("Wait for both fixed source measurement panels")
    matrices = {side: frozen(rt, root, side) for side in shared.WIDTH}
    screen = parents[protocol.SOLVE_GRAM_RUN][2]["source_screen"]
    for side, (ids, rx, day, errors) in matrices.items():
        if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), matched_panel(parents, project, side), strict=True)):
            raise ValueError("The diagnostic must preserve the original physical sample order")
        rng = np.random.default_rng(screen["bootstrap_seed"])
        cells = [np.flatnonzero(rx == label) for label in np.unique(rx)]
        draws = np.concatenate([rng.choice(cell, (screen["draws"], len(cell))) for cell in cells], axis=1)
        results = {}
        for scene, panel in zip(VIEWS, errors, strict=True):
            result = {}
            for label, values in zip(MODELS, panel, strict=True):
                changes = values[:, -1] - panel[0, :, -1]
                result[label] = dict(medians=dict(zip(METRICS, np.median(values, axis=0).tolist(), strict=True)),
                    mean_loss=float(values[:, -1].mean()), paired_mean_change=float(changes.mean()),
                    paired_mean_ci95=np.quantile(changes[draws].mean(axis=1), [.025, .975]).tolist(),
                    rx={str(rx[cell[0]]): dict(n=len(cell), median_loss=float(np.median(values[cell, -1])))
                        for cell in cells})
            results[scene] = result
        write(root / side / "gram-summary.json", dict(status="PHYSICS_MEASURED", source_truth_reads=0,
              target_reads=0, results=results))


def dispatch(runtime):
    rt, _, root, _ = spec(runtime)
    if set(rt["gpus"]) != set(shared.WIDTH) or len(set(rt["gpus"].values())) != 2:
        raise ValueError("The two native panels require distinct registered GPUs")
    root.mkdir()
    for side in shared.WIDTH:
        (root / side).mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(replay.child, runtime, root, "measure", side, gpu, module=MODULE)
                    for side, gpu in rt["gpus"].items()]
            for job in jobs:
                job.result()
        for side in shared.WIDTH:
            frozen(rt, root, side)
        atomic(root / "state.json", dict(status="MEASUREMENTS_FROZEN", target_reads=0))
        replay.child(runtime, root, "summarize", module=MODULE)
    except (OSError, RuntimeError, ValueError, AssertionError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    atomic(root / "state.json", dict(status="PHYSICS_MEASURED", source_truth_reads=0, target_reads=0))


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources", "gpus")}
    project = PurePosixPath(rt["project"])
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo),
              run_root=str(project / "runs" / RUN), release_root=str(project / "releases" / f"{RUN}-release"))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("dispatch", "measure", "summarize", "publish"):
        command = sub.add_parser(action)
        if action == "publish":
            for option in ("repo", "output", "context", "ssh-config"):
                command.add_argument("--" + option, type=Path, required=True)
        else:
            command.add_argument("runtime", type=Path)
            if action == "measure":
                command.add_argument("side", choices=tuple(shared.WIDTH))
    options = vars(parser.parse_args())
    action = options.pop("action")
    dict(dispatch=dispatch, measure=measure, summarize=summarize, publish=publish)[action](**options)
