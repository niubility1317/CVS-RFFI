"""Substitute the exact receiver action on frozen source-V observations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix, eye
import torch

from . import observation_gain_exact_source_v_probe as replay
from .observation_gain import load_observation_restorer
from .observation_gain_source import OracleBatch
from .physical_inverse import ReplayAction, convolution, full_kernels, solve_observations

RUN = "20261206-diagnostic-exact-source-v-operator-lora-wisig-s2026120541-r101"
SOLVER_RUN = "20261206-diagnostic-exact-source-v-solver-lora-wisig-s2026120541-r102"
MODULE = "experiments.pamf_lora_main.observation_gain_exact_source_v_action"
VIEWS = replay.protocol.original.VIEWS
PER_RECEIVER, COUNT, PANEL_SEED = 24, 120, 2026120701
MODES = (*replay.MODES[:4], "r92_exact_action", "r92_exact_both", "r92_exact_both_canonical",
         "inverse_raw", "inverse_noiseless")
SOLVER_VARIANTS = {"steps": (.7, 12), "strength": (12., 2), "joint": (12., 12)}
SOLVER_MODES = ("r92", "r92_known_noise", "r92_exact_action", "r92_exact_both")
read, write, atomic, shared = replay.read, replay.write, replay.atomic, replay.shared


def registered_modes(run_id):
    if run_id == RUN:
        return MODES
    if run_id == SOLVER_RUN:
        return (*MODES, *(f"{variant}_{mode}" for variant in SOLVER_VARIANTS for mode in SOLVER_MODES))
    raise ValueError("Unknown exact source diagnostic")


def spec(runtime):
    rt = read(runtime)
    project = Path(rt["project"])
    registered_modes(rt["run_id"])
    root = project / "runs" / rt["run_id"]
    if Path(rt["run_root"]) != root or Path(rt["release_root"]) != project / "releases" / f"{rt['run_id']}-release":
        raise ValueError("Expected the immutable exact source action diagnostic")
    parent_runtime = project / "releases" / f"{replay.RUN}-release" / "runtime.json"
    historical_rt, _, historical, parent, _ = replay.spec(parent_runtime)
    state = read(historical / "state.json")
    if (state.get("status"), state.get("truth_last"), state.get("target_reads")) != ("SOURCE_SCORED", True, 0):
        raise ValueError("Expected R100 exact source replay to have completed")
    return rt, project, root, historical_rt, historical, parent


def panel(rx):
    rng = np.random.default_rng(PANEL_SEED)
    groups = np.unique(rx)
    if len(groups) != 5 or any((rx == key).sum() != 120 for key in groups):
        raise ValueError("Expected the receiver-balanced R100 panel")
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(rx == key), PER_RECEIVER, replace=False)
                                   for key in groups]))


def action_from_trace(clean, aperture, history, metadata, trace, *, stationary_propagation=False):
    rows = np.arange(aperture.start, aperture.stop)
    kernels = full_kernels(metadata, trace)[aperture]
    if stationary_propagation:
        # Keep the trace's delays and boundary convention while removing samplewise tap variation.
        kernels = np.broadcast_to(kernels.mean(axis=0), kernels.shape)
    if history:
        padded = np.pad(np.arange(len(clean)), (history, 0), mode="reflect")
        positions = rows[:, None] - np.arange(kernels.shape[-1])[None, :] + history
        if positions.min() < 0 or positions.max() >= len(padded):
            raise ValueError("Channel taps exceed the reflected packet history")
        matrix = csr_matrix((kernels.ravel(), (np.repeat(np.arange(len(rows)), kernels.shape[-1]),
                                               padded[positions].ravel())), shape=(len(rows), len(clean)))
        matrix.eliminate_zeros()
    else:
        matrix = convolution(rows, kernels, len(clean))
    gain = 10. ** (metadata["agc_gain_db"] / 20.)
    action = ReplayAction(matrix, gain * trace["operator_main"][aperture], gain * trace["operator_image"][aperture])
    signal = gain * trace["pre_agc_signal"][aperture]
    error = np.linalg.norm(action(clean) - signal) / max(np.linalg.norm(signal), 1e-12)
    if not np.isfinite(error) or (not stationary_propagation and error > 2e-9):
        raise ValueError(f"Traced action does not reproduce the noiseless observation: {error:.5g}")
    return action, float(error)


def traced_packet(clean, received, scene, render):
    if scene == "clean":
        observed, noiseless = clean, clean
        action = ReplayAction(eye(len(clean), format="csr"), np.ones(len(clean)), np.zeros(len(clean)))
        error = 0.
    else:
        observed, noiseless, clean, *trace = render()
        action, error = action_from_trace(clean, *trace)
    if not np.array_equal(observed, received):
        raise ValueError("Traced replay does not equal the frozen source waveform")
    return noiseless, action, clean, error


def probe_packet(clean, received, scene, render):
    noiseless, action, clean, error = traced_packet(clean, received, scene, render)
    # LSMR uses an input-scaled regularizer so observations with different AGC are comparable.
    scale = np.sqrt(np.mean(np.abs(noiseless) ** 2)).item()
    scaled = ReplayAction(action.propagation, action.main / scale, action.image / scale)
    xs = solve_observations(scaled.operator(), (received / scale, noiseless / scale), damping=.05)
    nmse = [float(np.mean(abs(x - clean) ** 2) / max(np.mean(abs(clean) ** 2), 1e-12)) for x in xs]
    return noiseless, action, *xs, error, nmse


def solver_readouts(model, observed, noiseless, oracle):
    """Hold all network weights fixed and change only observation strength and Krylov steps."""
    cfg = model.config
    base = cfg["solve_strength"], cfg["cg_steps"]
    if base != (.7, 2):
        raise ValueError("The registered solver contrasts require the R92 baseline (.7, 2)")
    noise = observed - noiseless
    power = noiseless.abs().square().mean(-1).clamp_min(1e-12)
    readouts, fits = {}, {}
    try:
        for variant, (weight, steps) in SOLVER_VARIANTS.items():
            cfg.update(solve_strength=weight, cg_steps=steps)
            plain = model(observed)
            noise_only = model._restore(observed, known_noise=noise).restored
            with patch.object(model, "receive_action", return_value=oracle):
                action_only = model._restore(observed, capture=True)
                both = model._restore(observed, known_noise=noise, capture=True)
            for mode, wave in zip(SOLVER_MODES, (plain, noise_only, action_only.restored, both.restored), strict=True):
                readouts[f"{variant}_{mode}"] = wave
            for mode, result in (("exact_action", action_only), ("exact_both", both)):
                state = result.stages[-1].trajectory[-1]
                error = (oracle.apply(state) - noiseless).abs().square().mean(-1) / power
                if not bool(error.isfinite().all()):
                    raise FloatingPointError("Nonfinite final observation fit")
                fits[f"{variant}_{mode}"] = error.tolist()
    finally:
        cfg.update(solve_strength=base[0], cg_steps=base[1])
    return readouts, fits


def frozen_action_parent(project, side, ids, rx, day):
    root = project / "runs" / RUN
    historical_rt = read(project / "releases" / f"{RUN}-release" / "runtime.json")
    state = read(root / "state.json")
    if state != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0):
        raise ValueError("The R101 control must have completed independently")
    saved_ids, saved_rx, saved_day, decisions = frozen(historical_rt, root, side)
    if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), (saved_ids, saved_rx, saved_day), strict=True)):
        raise ValueError("R102 must use the exact frozen R101 panel")
    return decisions


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, old_rt, old_root, parent = spec(runtime)
    # The legacy reader and cache bootstrap also expose their historical simulator.
    release_code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(release_code))
    from leo_practical import channel

    if Path(channel.__file__).resolve().parents[1] != release_code:
        raise ValueError("Exact source action requires the current release simulator")
    shared.prior.base.numerical_policy()
    replay.protocol.verify_weights(parent[1], side, parent[0], parent[2])
    source, source_ids, _ = shared.source_access(rt, project, side)
    model = load_observation_restorer(parent[1] / side / "local025" / "model.pt", "cuda")
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)

    def classify(wave):
        logits = reader(wave)
        expected = (len(wave), shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side])
        if logits.shape != expected or not bool(logits.isfinite().all()):
            raise FloatingPointError("Invalid frozen reader scores")
        return logits.argmax(-1).tolist()

    smoke = shared.source_iq_tensor(replay.protocol.original.packets(source, source_ids[:2], side), "cuda")
    classify(model(smoke))
    action = ReplayAction(eye(smoke.shape[-1], format="csr"), np.ones(smoke.shape[-1]), np.zeros(smoke.shape[-1]))
    oracle = OracleBatch([action] * len(smoke))
    oracle.channel = SimpleNamespace(rotation=None)
    with patch.object(model, "receive_action", return_value=oracle):
        classify(model._restore(smoke, known_noise=torch.zeros_like(smoke)).restored)
    solver_diagnostic = rt["run_id"] == SOLVER_RUN
    if solver_diagnostic:
        readouts, _ = solver_readouts(model, smoke, smoke, oracle)
        for wave in readouts.values():
            classify(wave)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    ids, rx, day, previous = replay.frozen(old_rt, old_root, side)
    subset = panel(rx)
    ids, rx, day, previous = ids[subset], rx[subset], day[subset], previous[..., subset]
    known = frozen_action_parent(project, side, ids, rx, day) if solver_diagnostic else None
    clean, render = replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    rows = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[rows], ids):
        raise ValueError("Sampled packets do not match the frozen observed row order")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    matrix, diagnostics = [], {}
    batch_size = shared.prior.stage.BATCH[side]

    for j, scene in enumerate(VIEWS):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        observed_cpu = frame.received[replay.tensor(rows.astype(np.int64, copy=False), "cpu")]
        received = np.asarray(observed_cpu.tolist(), dtype=np.complex64)
        chunks, errors, nmse, fit_stats = [], [], [], {}
        for start in range(0, COUNT, batch_size):
            stop = min(start + batch_size, COUNT)
            observed = observed_cpu[start:stop].cuda()
            packet_probe = traced_packet if solver_diagnostic else probe_packet
            samples = [packet_probe(clean[i], received[i], scene, lambda: render(i, scene))
                       for i in range(start, stop)]
            signals, actions, *more = zip(*samples, strict=True)
            noiseless = shared.source_iq_tensor(np.stack(signals), "cuda")
            noise = observed - noiseless
            oracle = OracleBatch(actions)
            oracle.channel = SimpleNamespace(rotation=None)
            if solver_diagnostic:
                _, error = more
                if (classify(observed) != known[j, 0, start:stop].tolist()
                        or classify(noiseless) != known[j, 1, start:stop].tolist()):
                    raise ValueError("Raw or noiseless decisions differ from frozen R101 controls")
                readouts, fits = solver_readouts(model, observed, noiseless, oracle)
                chunks.append([classify(wave) for wave in readouts.values()])
                errors.extend(error)
                for mode, values in fits.items():
                    fit_stats.setdefault(mode, []).extend(values)
                continue
            inverse_raw, inverse_noiseless, error, residual = more
            learned = model(observed)
            noise_only = model._restore(observed, known_noise=noise).restored
            with patch.object(model, "receive_action", return_value=oracle):
                exact = model._restore(observed).restored
                both = model._restore(observed, known_noise=noise, capture=True)
            canonical = both.stages[-1].trajectory[-1]
            solved = [shared.source_iq_tensor(np.asarray(x, dtype=np.complex64), "cuda")
                      for x in (inverse_raw, inverse_noiseless)]
            chunks.append([classify(wave) for wave in (observed, noiseless, learned, noise_only,
                                                        exact, both.restored, canonical, *solved)])
            errors.extend(error)
            nmse.extend(residual)
        decisions = np.concatenate(chunks, axis=-1).astype(np.int16)
        if solver_diagnostic:
            decisions = np.concatenate((known[j], decisions), axis=0)
        if not np.array_equal(decisions[:4], previous[j, :4]):
            raise ValueError("Raw, noiseless, or R92 decisions differ from frozen R100 same-packet columns")
        matrix.append(decisions)
        diagnostics[scene] = dict(max_relative_action_error=max(errors))
        if solver_diagnostic:
            diagnostics[scene]["forward_noiseless_relative_mse_p50_p90"] = {
                key: np.quantile(value, [.5, .9]).tolist() for key, value in fit_stats.items()}
        else:
            diagnostics[scene]["inverse_clean_nmse_p50_p90"] = np.quantile(nmse, [.5, .9], axis=0).tolist()
        print("EXACT_SOURCE_ACTION_PREDICTED", side, scene, COUNT, max(errors), flush=True)

    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(matrix))
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", count=COUNT, code_commit=rt["code_commit"],
          cases=list(VIEWS), modes=list(registered_modes(rt["run_id"])), panel_seed=PANEL_SEED, diagnostics=diagnostics,
          exact_observed_replay=True, source_truth_reads=0, target_reads=0))


def frozen(rt, root, side):
    folder = root / side
    modes = registered_modes(rt["run_id"])
    proof = read(folder / "prediction.json")
    expected = dict(status="PREDICTIONS_FROZEN", count=COUNT, code_commit=rt["code_commit"], cases=list(VIEWS),
                    modes=list(modes), panel_seed=PANEL_SEED, exact_observed_replay=True,
                    source_truth_reads=0, target_reads=0)
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError("Incomplete frozen source action metadata")
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions = (saved[k] for k in ("ids", "rx", "day", "decisions"))
    if decisions.shape != (len(VIEWS), len(modes), COUNT):
        raise ValueError("Incomplete source action decision matrix")
    return ids, rx, day, decisions


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, old_rt, old_root, parent = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Source truth requires completed predictions on both sides")
    matrices = {side: frozen(rt, root, side) for side in shared.WIDTH}
    modes = registered_modes(rt["run_id"])
    for side, (ids, rx, day, decisions) in matrices.items():
        old_ids, old_rx, old_day, _ = replay.frozen(old_rt, old_root, side)
        subset = panel(old_rx)
        if any(not np.array_equal(a, b[subset]) for a, b in zip((ids, rx, day), (old_ids, old_rx, old_day), strict=True)):
            raise ValueError("Frozen action panel differs from the prescribed R100 selection")
        c_ids, c_rx, c_day, controls, *_ = replay.protocol.original_predictions(parent[0], project, side, parent[2])
        if any(not np.array_equal(a, b) for a, b in zip((old_ids, old_rx, old_day), (c_ids, c_rx, c_day), strict=True)):
            raise ValueError("Same-side comparison controls do not match R100")
        truth = source_truth(project, side, ids, rx)
        prior_results = read(old_root / side / "source-scores.json")["results"]
        control_names = (*replay.protocol.original.CONTROLS, *replay.protocol.original.READOUTS)
        rng = np.random.default_rng(2026120315)
        cells = [np.flatnonzero(rx == key) for key in np.unique(rx)]
        draws = np.concatenate([rng.choice(cell, (1500, len(cell))) for cell in cells], axis=1)
        results = {}
        for i, scene in enumerate(VIEWS):
            hits = dict(zip(modes, decisions[i] == truth, strict=True))
            strong = prior_results[scene]["strong_reference"]
            hits[strong] = controls[i, control_names.index(strong), subset] == truth
            references = ("raw", "noiseless_observation", "r92", "r92_known_noise", "r92_exact_action",
                          "r92_exact_both", "inverse_raw", strong)
            rows = {}
            for mode, hit in hits.items():
                intervals = {}
                variant, _, suffix = mode.partition("_")
                paired = tuple(f"{axis}_{suffix}" for axis in ("steps", "strength")) if variant == "joint" else ()
                for ref in (*references, *paired):
                    delta = hit.astype(np.int8) - hits[ref].astype(np.int8)
                    intervals[ref] = {**shared.count_delta(hit, hits[ref]),
                                      "ci95_pp": np.quantile(delta[draws].mean(-1) * 100, [.025, .975]).tolist()}
                rows[mode] = dict(correct=int(hit.sum()), comparisons=intervals,
                                  rx={str(key): int(hit[rx == key].sum()) for key in np.unique(rx)})
            results[scene] = dict(readouts=rows, strong_reference=strong)
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0,
              physical_packets=len(ids), results=results))


def dispatch(runtime):
    rt, _, root, *_ = spec(runtime)
    if set(rt["gpus"]) != set(shared.WIDTH) or len(set(rt["gpus"].values())) != 2:
        raise ValueError("Expected one distinct GPU per side")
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
            frozen(rt, root, side)
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
        replay.child(runtime, root, "score", module=MODULE)
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    atomic(root / "state.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0))


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    ctx = read(context)
    run = ctx.get("run_id", RUN)
    registered_modes(run)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources", "gpus")}
    project = PurePosixPath(rt["project"])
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
