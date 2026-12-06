"""Replay exact registered source-V reception and isolate added simulation noise."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor
from . import observation_gain_clean_source as protocol
from .observation_gain import load_observation_restorer, rms

RUN = "20261206-diagnostic-exact-source-v-noise-lora-wisig-s2026120541-r100"
PARENT = "20261206-phase1-local-waveform-lora-wisig-s2026120541-r92"
GUIDED = "20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98"
MODULE = "experiments.pamf_lora_main.observation_gain_exact_source_v_probe"
WISIG_GENERATOR = "pamf_reception_restoration_20261019_r02"
LORA_NAMESPACE = "20261125-diagnostic-lora-w24-native-residual-source-s2026112559-r01"
MODES = ("raw", "noiseless_observation", "r92", "r92_known_noise", "r98", "r98_known_noise")
read, write, atomic, shared = protocol.read, protocol.write, protocol.atomic, protocol.shared


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    if rt["run_id"] != RUN or root != project / "runs" / RUN:
        raise ValueError("Expected the immutable source replay diagnostic")
    parents = []
    for run in (PARENT, GUIDED):
        parent_rt, _, parent_root, cfg = protocol.spec(project / "releases" / f"{run}-release" / "runtime.json")
        state = read(parent_root / "state.json")
        if state.get("status") != "SOURCE_SCORED" or state.get("target_reads") != 0:
            raise ValueError("Expected same-side frozen source-scored weights")
        parents.append((parent_rt, parent_root, cfg))
    return rt, project, root, *parents


def archive_channel(path):
    """Read the original WiSig validation simulator without changing the active module paths."""
    name = "r100_wisig_validation_channel"
    definition = importlib.util.spec_from_file_location(name, path)
    if definition is None or definition.loader is None:
        raise ImportError("Cannot import the registered WiSig validation simulator")
    module = importlib.util.module_from_spec(definition)
    sys.modules[name] = module
    definition.loader.exec_module(module)
    return module


def split_received(observation, metadata, trace):
    gain = 10. ** (metadata["agc_gain_db"] / 20.)
    before_agc = trace["pre_agc_signal"]
    noise = trace["pre_agc_noise"]
    if not np.array_equal(((before_agc + noise) * gain).astype(observation.dtype), observation):
        raise ValueError("Recorded signal and noise do not replay the observation exactly")
    signal = (before_agc * gain).astype(observation.dtype)
    return signal


def replay_lora(packet, receiver, row, scene, *, with_action=False):
    from leo_practical.channel import ChannelStream, normalize_input, stable_seed
    from .packet_physics import CONTEXT, channel, hardware

    normalized, _ = normalize_input(packet)
    cfg = channel(scene)
    latency = cfg.fractional_delay_half_length
    seed = stable_seed(2026112207, LORA_NAMESPACE, scene, receiver, str(int(row)))
    stream = ChannelStream(cfg, seed, hardware(scene, f"{LORA_NAMESPACE}/{receiver}"))
    trace_options = {"return_operator": True} if with_action else {}
    full, meta, trace = stream.process(np.pad(normalized, (0, latency)),
                                      preceding_context=np.zeros(CONTEXT, dtype=normalized.dtype),
                                      return_traces=True, **trace_options)
    if meta["boundary"] != "provided_context" or meta["channel_equalization_applied"]:
        raise ValueError("LoRa replay must use registered zero external context without EQ")
    aperture = slice(latency, latency + len(packet))
    output = full[aperture], split_received(full, meta, trace)[aperture]
    return (*output, normalized, aperture, 0, meta, trace) if with_action else output


def replay_wisig(packet, receiver, day, physical_id, scene, simulator, *, with_action=False):
    # Same Config and draw0 namespace as the archived paired Full validation producer.
    cfg = simulator.Config(fs_hz=25e6, fc_hz=2462e6, scenario=scene, processing_route="full",
                           mode="post_sync", equalization_enabled=False, reference_snr_db=30., boundary="reflect")
    session = f"rx{receiver}:day{day}:eq1"
    hardware = simulator.receiver_for_session(cfg, 2026101902, session)
    seed = simulator.stable_seed(2026101901, "restoration/validation/draw0", scene, str(physical_id))
    stream = simulator.ChannelStream(cfg, seed, hardware)
    trace_options = {"return_operator": True} if with_action else {}
    received, meta, trace = stream.process(packet, return_traces=True, **trace_options)
    if meta["channel_equalization_applied"]:
        raise ValueError("WiSig replay must use registered no-EQ input")
    output = received, split_received(received, meta, trace)
    return (*output, packet, slice(0, len(packet)), stream.history_size, meta, trace) if with_action else output


def replay_inputs(project, side, ids, rx, day, *, with_action=False):
    from . import unified_inherited_v_truth as validation

    if side == "lora":
        from .full_packet_views import native, source_contract

        root = validation.lora_source(project)
        cfg = source_contract(root)
        with np.load(root / "V_metadata.npz", allow_pickle=False) as saved:
            rows = validation.aligned_rows(ids, saved["ids"])
            if not np.array_equal(rx, np.asarray(validation.SOURCE)[saved["rx_i"][rows]]):
                raise ValueError("Replay source receivers differ from the frozen LoRa panel")
        clean = native(root, "V", cfg["counts"]["V"])[rows]
        return clean, lambda i, scene: replay_lora(clean[i], rx[i], rows[i], scene, with_action=with_action)
    _, root = validation.wisig_config(project)
    rows = validation.aligned_rows(ids, validation.load_array(root, "physical_ids"))
    if (not np.array_equal(rx, validation.load_array(root, "rx")[rows])
            or not np.array_equal(day, validation.load_array(root, "day")[rows])
            or not np.all(validation.load_array(root, "roles")[rows] == "V")):
        raise ValueError("Replay input must match the frozen WiSig source roles, receivers and days")
    values = validation.load_array(root, "clean")[rows]
    clean = values[:, 0] + 1j * values[:, 1]
    if with_action:
        from leo_practical import channel as simulator
    else:
        simulator = archive_channel(project / "releases" / WISIG_GENERATOR / "code" / "leo_practical" / "channel.py")
    return clean, lambda i, scene: replay_wisig(clean[i], rx[i], day[i], ids[i], scene, simulator, with_action=with_action)


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, parent, guided = spec(runtime)
    shared.prior.base.numerical_policy()
    for info in (parent, guided):
        protocol.verify_weights(info[1], side, info[0], info[2])
    source, source_ids, _ = shared.source_access(rt, project, side)
    ids, rx, day, old, *_ = protocol.frozen(parent[0], project, parent[1], parent[2], side)
    g_ids, g_rx, g_day, prior_guided, *_ = protocol.frozen(guided[0], project, guided[1], guided[2], side)
    if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), (g_ids, g_rx, g_day), strict=True)):
        raise ValueError("Frozen r92 and r98 panels differ")
    reference = protocol.original_predictions(parent[0], project, side, parent[2])[3]
    modes = (*protocol.original.CONTROLS, *protocol.original.READOUTS)
    expected_raw = reference[:, modes.index("raw")]
    expected_models = (old[:, 0, protocol.READOUTS.index("final")],
                       prior_guided[:, 0, protocol.READOUTS.index("final")])
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    rows = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[rows], ids):
        raise ValueError("Source-V cache has different physical row order")
    indices = tensor(rows.astype(np.int64, copy=False), "cpu")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    models = (load_observation_restorer(parent[1] / side / "local025" / "model.pt", "cuda"),
              load_observation_restorer(guided[1] / side / "teacher025" / "model.pt", "cuda"))

    def classify(wave):
        logits = reader(wave)
        expected = (len(wave), shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side])
        if logits.shape != expected or not bool(logits.isfinite().all()):
            raise FloatingPointError("Invalid frozen reader scores")
        return logits.argmax(-1).tolist()

    smoke = shared.source_iq_tensor(protocol.original.packets(source, source_ids[:2], side), "cuda")
    for model in models:
        classify(model(smoke))
        classify(model._restore(smoke, known_noise=torch.zeros_like(smoke)).restored)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    clean, replay = replay_inputs(project, side, ids, rx, day)
    all_decisions, all_doses = [], []
    for scene_index, scene in enumerate(protocol.original.VIEWS):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        raw_cpu = frame.received[indices]
        if scene == "clean":
            rendered, signal = clean, clean
        else:
            rendered, signal = (np.stack(x) for x in zip(*(replay(i, scene) for i in range(len(ids))), strict=True))
        rendered = shared.source_iq_tensor(rendered, "cpu")
        if not torch.equal(rendered, raw_cpu):
            raise ValueError(f"Source-V exact replay mismatch for {side} {scene}: max error {float((rendered - raw_cpu).abs().max())}")
        candidates = []
        doses = []
        clean_signal = shared.source_iq_tensor(signal, "cpu")
        batch_size = shared.prior.stage.BATCH[side]
        for observed, noiseless in zip(raw_cpu.split(batch_size), clean_signal.split(batch_size), strict=True):
            observed, noiseless = observed.cuda(), noiseless.cuda()
            noise = observed - noiseless
            waves = [observed, noiseless]
            for model in models:
                waves.append(model(observed))
                waves.append(model._restore(observed, known_noise=noise).restored)
            candidates.append(np.asarray([classify(wave) for wave in waves], dtype=np.int16))
            doses.extend((rms(noise) / rms(observed)).flatten().tolist())
        decisions = np.concatenate(candidates, axis=-1)
        for index, frozen in ((0, expected_raw), (2, expected_models[0]), (4, expected_models[1])):
            if not np.array_equal(decisions[index], frozen[scene_index]):
                raise ValueError("Frozen source V raw or restoration decisions did not repeat")
        all_decisions.append(decisions)
        all_doses.append(np.quantile(doses, [.1, .5, .9]).tolist())
        print("EXACT_SOURCE_V_REPLAY_PREDICTED", side, scene, len(ids), flush=True)
    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(all_decisions))
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", count=len(ids), parent=PARENT, guided=GUIDED,
          code_commit=rt["code_commit"], cases=list(protocol.original.VIEWS), modes=list(MODES),
          exact_observed_replay=True, noise_rms_over_observed_p10_p50_p90=all_doses,
          source_truth_reads=0, target_reads=0))


def frozen(rt, root, side):
    proof = read(root / side / "prediction.json")
    expected = dict(status="PREDICTIONS_FROZEN", count=600, parent=PARENT, guided=GUIDED, code_commit=rt["code_commit"],
                    cases=list(protocol.original.VIEWS), modes=list(MODES), exact_observed_replay=True,
                    source_truth_reads=0, target_reads=0)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected complete, exact replay predictions")
    with np.load(root / side / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions = (saved[k] for k in ("ids", "rx", "day", "decisions"))
    if decisions.shape != (len(protocol.original.VIEWS), len(MODES), 600):
        raise ValueError("Incomplete replay decision matrix")
    return ids, rx, day, decisions


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, parent, _ = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Source truth requires both completed prediction panels")
    matrices = {side: frozen(rt, root, side) for side in shared.WIDTH}
    control_names = (*protocol.original.CONTROLS, *protocol.original.READOUTS)
    for side, (ids, rx, day, decisions) in matrices.items():
        c_ids, c_rx, c_day, controls, *_ = protocol.original_predictions(parent[0], project, side, parent[2])
        if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), (c_ids, c_rx, c_day), strict=True)):
            raise ValueError("Replay controls have different source-V order")
        truth = source_truth(project, side, ids, rx)
        rng = np.random.default_rng(2026120315)
        groups = [np.flatnonzero(rx == label) for label in np.unique(rx)]
        draws = np.concatenate([rng.choice(group, (1500, len(group))) for group in groups], axis=1)
        results = {}
        for index, scene in enumerate(protocol.original.VIEWS):
            scene_results = {}
            strong_names = ("full", "other", "half_strength_merge")
            strong = max(strong_names, key=lambda k: int((controls[index, control_names.index(k)] == truth).sum()))
            baseline = {"raw": decisions[index, 0] == truth,
                        "r92": decisions[index, 2] == truth, "r98": decisions[index, 4] == truth,
                        strong: controls[index, control_names.index(strong)] == truth}
            for mode, column in zip(MODES, decisions[index], strict=True):
                hit = column == truth
                rows = {}
                for name, reference in baseline.items():
                    change = hit.astype(np.int8) - reference.astype(np.int8)
                    rows[name] = dict(**shared.count_delta(hit, reference), reference_correct=int(reference.sum()),
                                      ci95_pp=np.quantile(change[draws].mean(-1) * 100., [.025, .975]).tolist())
                by_rx = {str(key): dict(n=int(mask.sum()), correct=int((hit & mask).sum()),
                                        **shared.count_delta(hit[mask], baseline[strong][mask]))
                         for key in np.unique(rx) for mask in (rx == key,)}
                scene_results[mode] = dict(correct=int(hit.sum()), comparisons=rows, rx=by_rx)
            results[scene] = dict(strong_reference=strong, readouts=scene_results)
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0,
              exact_observed_replay=True, physical_packets=len(ids), results=results))


def child(runtime, root, stage, side=None, gpu=None, *, module=MODULE):
    argv = [sys.executable, "-u", "-m", module, stage, str(runtime)]
    folder = root
    if side is not None:
        argv.append(side)
        folder /= side
    if gpu is not None and shared.free_memory().get(gpu, 0) < shared.MIN_FREE_MIB[side]:
        raise RuntimeError("GPU below registered free-memory floor")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with (folder / f"{stage}.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("WORKER", stage, side, process.pid, gpu, flush=True)
        if process.wait():
            raise RuntimeError(f"{stage} {side} failed; inspect its log")


def dispatch(runtime):
    rt, project, root, *_ = spec(runtime)
    if set(rt["gpus"]) != set(shared.WIDTH) or len(set(rt["gpus"].values())) != 2:
        raise ValueError("Expected one distinct registered GPU per side")
    root.mkdir()
    for side in rt["gpus"]:
        (root / side).mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(child, runtime, root, "predict", side, gpu) for side, gpu in rt["gpus"].items()]
            for job in jobs:
                job.result()
        for side in rt["gpus"]:
            frozen(rt, root, side)
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
        child(runtime, root, "score")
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
