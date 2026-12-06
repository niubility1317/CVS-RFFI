"""Separate receiver propagation, image, and solver effects on the frozen R105 source panel."""

import argparse
import os
from pathlib import Path, PurePosixPath
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import observation_gain_exact_source_v_action as exact
from . import observation_gain_noise_axes as axes
from .observation_gain import load_observation_restorer
from .physical_inverse import ReplayAction

PREVIOUS_RUN = "20261206-diagnostic-source-v-action-components-lora-wisig-s2026120541-r109"
RUN = "20261206-diagnostic-source-v-action-components-lora-wisig-s2026120541-r110"
MODULE = "experiments.pamf_lora_main.observation_gain_action_components"
OPERATORS = ("learned", "stationary", "no_image", "exact")
MODES = ("raw", "noiseless_observation", "r105",
         *(f"{setting}_{name}" for setting in axes.SOLVERS for name in OPERATORS))
read, write, atomic, shared = axes.read, axes.write, axes.atomic, axes.shared


def spec(runtime):
    rt = read(runtime)
    project = Path(rt["project"])
    root = project / "runs" / RUN
    if (rt["run_id"] != RUN or Path(rt["run_root"]) != root
            or Path(rt["release_root"]) != project / "releases" / f"{RUN}-release"):
        raise ValueError("Expected the registered immutable action-component run")
    prior = axes.spec(project / "releases" / f"{axes.RUN}-release" / "runtime.json")
    if read(prior[2] / "state.json") != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0):
        raise ValueError("Expected the completed R106 noise reference")
    return rt, project, root, prior


def action_components(clean, received, scene, render):
    if scene == "clean":
        noiseless, oracle, canonical, _ = exact.traced_packet(clean, received, scene, render)
        return noiseless, canonical, (oracle, oracle, oracle)
    observed, noiseless, canonical, *trace = render()
    if not np.array_equal(observed, received):
        raise ValueError("Action components must reproduce the frozen observation")
    oracle, _ = exact.action_from_trace(canonical, *trace)
    stationary, _ = exact.action_from_trace(canonical, *trace, stationary_propagation=True)
    no_image = ReplayAction(oracle.propagation, oracle.main, np.zeros_like(oracle.image))
    return noiseless, canonical, (stationary, no_image, oracle)


def solver_readouts(model, raw, noiseless, canonical, operators):
    noise = raw - noiseless
    denominator = noiseless.abs().square().mean(-1).clamp_min(1e-12)
    oracle = operators[-1]
    cfg = model.config
    original = cfg["solve_strength"], cfg["cg_steps"]
    if original != axes.SOLVERS["fixed"]:
        raise ValueError("Expected original R105 solve settings")

    def mismatch(predicted, reference):
        return ((predicted - reference).abs().square().mean(-1) / denominator).tolist()

    raw_result = model._restore(raw, action_probe=canonical)
    metrics = {"forward_learned": mismatch(raw_result.probe_forward, noiseless)}
    for name, operator in zip(OPERATORS[1:], operators, strict=True):
        metrics[f"forward_{name}"] = mismatch(operator.apply(canonical), noiseless)
    result = [raw_result.restored]
    try:
        for setting, (weight, steps) in axes.SOLVERS.items():
            cfg.update(solve_strength=weight, cg_steps=steps)
            learned = model._restore(raw, known_noise=noise, capture=True)
            solved = [learned]
            for operator in operators:
                with patch.object(model, "receive_action", return_value=operator):
                    solved.append(model._restore(raw, known_noise=noise, capture=True))
            for name, item in zip(OPERATORS, solved, strict=True):
                result.append(item.restored)
                for stage, readout in enumerate(item.stages, 1):
                    _, proposal, state = readout.trajectory
                    metrics[f"{setting}_{name}_pre{stage}"] = mismatch(oracle.apply(proposal), noiseless)
                    metrics[f"{setting}_{name}_post{stage}"] = mismatch(oracle.apply(state), noiseless)
    finally:
        cfg.update(solve_strength=original[0], cg_steps=original[1])
    return result, metrics


def oracle_batch(actions):
    batch = exact.OracleBatch(actions)
    batch.channel = SimpleNamespace(rotation=None)
    return batch


def prepare_batch(clean, received, scene, render, device):
    items = [action_components(c, y, scene, get) for c, y, get in zip(clean, received, render, strict=True)]
    signals, coordinates, operators = zip(*items, strict=True)
    # The LoRa simulator normalizes the canonical packet in complex128.
    known = shared.source_iq_tensor(np.asarray(signals, dtype=np.complex64), device)
    canonical = shared.source_iq_tensor(np.asarray(coordinates, dtype=np.complex64), device)
    actions = tuple(oracle_batch(component) for component in zip(*operators, strict=True))
    return known, canonical, actions


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, prior = spec(runtime)
    r106_rt, _, r106, r105_rt, r105, cfg = prior
    release_code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(release_code))
    from leo_practical import channel

    if Path(channel.__file__).resolve().parents[1] != release_code:
        raise ValueError("Action tracing requires the registered current simulator")
    shared.prior.base.numerical_policy()
    exact.replay.protocol.verify_weights(r105, side, r105_rt, cfg)
    source, source_ids, _ = shared.source_access(rt, project, side)
    model = load_observation_restorer(r105 / side / axes.ARM / "model.pt", "cuda")
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)

    def classify(wave):
        logits = reader(wave)
        classes = shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]
        if logits.shape != (len(wave), classes) or not bool(logits.isfinite().all()):
            raise FloatingPointError("Invalid frozen source logits")
        return logits.argmax(-1).tolist()

    smoke = shared.source_iq_tensor(exact.replay.protocol.original.packets(source, source_ids[:2], side), "cuda")
    smoke_iq = np.asarray(smoke.tolist(), dtype=np.complex64)
    y, canonical, operators = prepare_batch(smoke_iq, smoke_iq, "clean", (None,) * len(smoke), "cuda")
    waves, _ = solver_readouts(model, smoke, y, canonical, operators)
    for wave in waves:
        classify(wave)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    ids, rx, day, old = axes.frozen(r106_rt, r106, cfg, side)
    subset = exact.panel(rx)
    ids, rx, day, old = ids[subset], rx[subset], day[subset], old[..., subset]
    clean, render = exact.replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    rows = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[rows], ids):
        raise ValueError("Stationary action probe does not align with frozen physical packet IDs")
    indices = exact.replay.tensor(rows, "cpu")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    results, diagnostics = [], {}
    batch_size = shared.prior.stage.BATCH[side]
    prior_modes = ("raw", "noiseless_observation", "fixed_learned", "fixed_both", "strong_both")
    modes = ("raw", "noiseless_observation", "r105", "fixed_learned", "strong_learned")
    for j, scene in enumerate(exact.VIEWS):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        observed = frame.received[indices]
        chunks, stats = [], {}
        for start in range(0, len(ids), batch_size):
            stop = min(len(ids), start + batch_size)
            raw = observed[start:stop]
            known, canonical, operators = prepare_batch(clean[start:stop], np.asarray(raw.tolist(), dtype=np.complex64),
                scene, (lambda i=i: render(i, scene) for i in range(start, stop)), "cuda")
            raw = raw.cuda()
            waves, metrics = solver_readouts(model, raw, known, canonical, operators)
            chunks.append([classify(wave) for wave in (raw, known, *waves)])
            for name, value in metrics.items():
                stats.setdefault(name, []).extend(value)
        decisions = np.concatenate(chunks, axis=-1).astype(np.int16)
        for mode, prior_mode in zip(modes, prior_modes, strict=True):
            if not np.array_equal(decisions[MODES.index(mode)], old[j, axes.MODES.index(prior_mode)]):
                raise ValueError(f"{mode} differs from R106 frozen same-packet reference")
        results.append(decisions)
        if not all(np.isfinite(value).all() for value in stats.values()):
            raise FloatingPointError("Nonfinite action mismatch")
        diagnostics[scene] = {name: np.quantile(value, [.1, .5, .9]).tolist() for name, value in stats.items()}
        print("SOURCE_ACTION_COMPONENTS_PREDICTED", side, scene, len(ids), flush=True)
    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(results))
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", count=exact.COUNT,
          code_commit=rt["code_commit"], cases=list(exact.VIEWS), modes=list(MODES), diagnostics=diagnostics,
          exact_observed_replay=True, source_truth_reads=0, target_reads=0))


def frozen(rt, root, side):
    folder = root / side
    proof = read(folder / "prediction.json")
    expected = dict(status="PREDICTIONS_FROZEN", count=exact.COUNT, code_commit=rt["code_commit"],
                    cases=list(exact.VIEWS), modes=list(MODES), exact_observed_replay=True,
                    source_truth_reads=0, target_reads=0)
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError("Missing frozen source action components")
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions = (saved[k] for k in ("ids", "rx", "day", "decisions"))
    if decisions.shape != (len(exact.VIEWS), len(MODES), exact.COUNT):
        raise ValueError("Incomplete action-component decisions")
    return ids, rx, day, decisions


def completed_wisig(project):
    root = project / "runs" / PREVIOUS_RUN
    rt = read(project / "releases" / f"{PREVIOUS_RUN}-release" / "runtime.json")
    state = read(root / "state.json")
    if (rt["run_id"], Path(rt["run_root"]), state.get("status"), state.get("target_reads")) != (
            PREVIOUS_RUN, root, "TECHNICAL_FAILURE", 0):
        raise ValueError("Expected the original failed run with unchanged frozen WiSig predictions")
    return frozen(rt, root, "wisig")


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, prior = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Source truth is available only after both source prediction panels freeze")
    matrices = {"lora": frozen(rt, root, "lora"), "wisig": completed_wisig(project)}
    r106_rt, _, r106, r105_rt, r105, cfg = prior
    for side, (ids, rx, day, decisions) in matrices.items():
        before = axes.frozen(r106_rt, r106, cfg, side)
        subset = exact.panel(before[1])
        if any(not np.array_equal(a, b[subset]) for a, b in zip((ids, rx, day), before[:3], strict=True)):
            raise ValueError("Source panel IDs differ from the registered balanced sample")
        controls = exact.replay.protocol.frozen(r105_rt, project, r105, cfg, side)
        if any(not np.array_equal(a, b) for a, b in zip(before[:3], controls[:3], strict=True)):
            raise ValueError("Control and candidate physical packets differ")
        truth = source_truth(project, side, ids, rx)
        cells = [np.flatnonzero(rx == key) for key in np.unique(rx)]
        rng = np.random.default_rng(cfg["source_screen"]["bootstrap_seed"])
        draws = np.concatenate([rng.choice(cell, (cfg["source_screen"]["draws"], len(cell))) for cell in cells], axis=1)
        results = {}
        references = exact.replay.protocol.original.CONTROLS[:-1]
        for index, scene in enumerate(exact.VIEWS):
            hits = dict(zip(MODES, decisions[index] == truth, strict=True))
            control_hits = {key: controls[-1][index, j, subset] == truth for j, key in enumerate(references)}
            strong = max(control_hits, key=lambda key: int(control_hits[key].sum()))
            hits["strongest_control"] = control_hits[strong]
            contrasts = {}
            pairs = [(f"strong_{name}", f"fixed_{name}") for name in OPERATORS]
            for setting in axes.SOLVERS:
                pairs.extend((f"{setting}_exact", f"{setting}_{ref}") for ref in OPERATORS[:-1])
                pairs.append((f"{setting}_exact", "strongest_control"))
            for first, second in pairs:
                a, b = hits[first], hits[second]
                delta = a.astype(np.int8) - b.astype(np.int8)
                contrasts[f"{first}_vs_{second}"] = dict(**shared.count_delta(a, b),
                    ci95_pp=np.quantile(delta[draws].mean(-1) * 100, [.025, .975]).tolist())
            results[scene] = dict(counts={k: int(v.sum()) for k, v in hits.items()}, contrasts=contrasts,
                                  strongest_control=strong,
                                  rx={str(rx[cell[0]]): {k: int(v[cell].sum()) for k, v in hits.items()} for cell in cells})
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0,
              physical_packets=len(ids), results=results))


def dispatch(runtime):
    rt, project, root, _ = spec(runtime)
    if set(rt["gpus"]) != {"lora"}:
        raise ValueError("The replacement run allocates a GPU only to LoRa")
    completed_wisig(project)
    root.mkdir()
    for side in shared.WIDTH:
        (root / side).mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))
    try:
        exact.replay.child(runtime, root, "predict", "lora", rt["gpus"]["lora"], module=MODULE)
        frozen(rt, root, "lora")
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
        exact.replay.child(runtime, root, "score", module=MODULE)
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
