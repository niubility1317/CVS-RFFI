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
MODULE = "experiments.pamf_lora_main.observation_gain_exact_source_v_action"
VIEWS = replay.protocol.original.VIEWS
PER_RECEIVER, COUNT, PANEL_SEED = 24, 120, 2026120701
MODES = (*replay.MODES[:4], "r92_exact_action", "r92_exact_both", "r92_exact_both_canonical",
         "inverse_raw", "inverse_noiseless")
read, write, atomic, shared = replay.read, replay.write, replay.atomic, replay.shared


def spec(runtime):
    rt = read(runtime)
    project = Path(rt["project"])
    root = project / "runs" / RUN
    if rt["run_id"] != RUN or Path(rt["run_root"]) != root:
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


def action_from_trace(clean, aperture, history, metadata, trace):
    rows = np.arange(aperture.start, aperture.stop)
    kernels = full_kernels(metadata, trace)[aperture]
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
    if not np.isfinite(error) or error > 2e-9:
        raise ValueError(f"Traced action does not reproduce the noiseless observation: {error:.5g}")
    return action, float(error)


def probe_packet(clean, received, scene, render):
    if scene == "clean":
        observed, noiseless = clean, clean
        action = ReplayAction(eye(len(clean), format="csr"), np.ones(len(clean)), np.zeros(len(clean)))
        error = 0.
    else:
        observed, noiseless, clean, *trace = render()
        action, error = action_from_trace(clean, *trace)
    if not np.array_equal(observed, received):
        raise ValueError("Traced replay does not equal the frozen source waveform")
    # LSMR uses an input-scaled regularizer so observations with different AGC are comparable.
    scale = np.sqrt(np.mean(np.abs(noiseless) ** 2)).item()
    scaled = ReplayAction(action.propagation, action.main / scale, action.image / scale)
    xs = solve_observations(scaled.operator(), (observed / scale, noiseless / scale), damping=.05)
    nmse = [float(np.mean(abs(x - clean) ** 2) / max(np.mean(abs(clean) ** 2), 1e-12)) for x in xs]
    return noiseless, action, *xs, error, nmse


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
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    ids, rx, day, previous = replay.frozen(old_rt, old_root, side)
    subset = panel(rx)
    ids, rx, day, previous = ids[subset], rx[subset], day[subset], previous[..., subset]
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
        chunks, errors, nmse = [], [], []
        for start in range(0, COUNT, batch_size):
            stop = min(start + batch_size, COUNT)
            samples = [probe_packet(clean[i], received[i], scene, lambda: render(i, scene))
                       for i in range(start, stop)]
            signals, actions, inverse_raw, inverse_noiseless, error, residual = zip(*samples, strict=True)
            observed = observed_cpu[start:stop].cuda()
            noiseless = shared.source_iq_tensor(np.stack(signals), "cuda")
            noise = observed - noiseless
            learned = model(observed)
            noise_only = model._restore(observed, known_noise=noise).restored
            oracle = OracleBatch(actions)
            oracle.channel = SimpleNamespace(rotation=None)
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
        if not np.array_equal(decisions[:4], previous[j, :4]):
            raise ValueError("Raw, noiseless, or R92 decisions differ from frozen R100 same-packet columns")
        matrix.append(decisions)
        diagnostics[scene] = dict(max_relative_action_error=max(errors), inverse_clean_nmse_p50_p90=
                                  np.quantile(nmse, [.5, .9], axis=0).tolist())
        print("EXACT_SOURCE_ACTION_PREDICTED", side, scene, COUNT, max(errors), flush=True)

    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(matrix))
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", count=COUNT, code_commit=rt["code_commit"],
          cases=list(VIEWS), modes=list(MODES), panel_seed=PANEL_SEED, diagnostics=diagnostics,
          exact_observed_replay=True, source_truth_reads=0, target_reads=0))


def frozen(rt, root, side):
    folder = root / side
    proof = read(folder / "prediction.json")
    expected = dict(status="PREDICTIONS_FROZEN", count=COUNT, code_commit=rt["code_commit"], cases=list(VIEWS),
                    modes=list(MODES), panel_seed=PANEL_SEED, exact_observed_replay=True,
                    source_truth_reads=0, target_reads=0)
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError("Incomplete frozen source action metadata")
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions = (saved[k] for k in ("ids", "rx", "day", "decisions"))
    if decisions.shape != (len(VIEWS), len(MODES), COUNT):
        raise ValueError("Incomplete source action decision matrix")
    return ids, rx, day, decisions


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, old_rt, old_root, parent = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Source truth requires completed predictions on both sides")
    matrices = {side: frozen(rt, root, side) for side in shared.WIDTH}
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
            hits = dict(zip(MODES, decisions[i] == truth, strict=True))
            strong = prior_results[scene]["strong_reference"]
            hits[strong] = controls[i, control_names.index(strong), subset] == truth
            references = ("raw", "noiseless_observation", "r92", "r92_known_noise", "r92_exact_action",
                          "r92_exact_both", "inverse_raw", strong)
            rows = {}
            for mode, hit in hits.items():
                intervals = {}
                for ref in references:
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
