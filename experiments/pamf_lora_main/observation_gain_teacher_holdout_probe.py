"""Test frozen-reader guidance on new physically held-out source-U packets."""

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
from .observation_gain_train import TEACHER_CONFIDENCE, simulate_packet
from torch.nn import functional as F

RUN = "20261206-diagnostic-clean-teacher-holdout-lora-wisig-s2026120541-r99"
PARENT = "20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98"
BASE = "20261206-phase1-local-waveform-lora-wisig-s2026120541-r92"
POOL = "20261206-phase1-expanded-source-lora-wisig-s2026120541-r60"
MODULE = "experiments.pamf_lora_main.observation_gain_teacher_holdout_probe"
read, write, atomic, shared = protocol.read, protocol.write, protocol.atomic, protocol.shared
SCENES = ("practical_low_suburban", "practical_low_urban")


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    if rt["run_id"] != RUN or root != project / "runs" / RUN:
        raise ValueError("Expected the registered immutable source teacher diagnostic")
    parent_rt, _, parent_root, cfg = protocol.spec(project / "releases" / f"{PARENT}-release" / "runtime.json")
    base_rt, _, base_root, base_cfg = protocol.spec(project / "releases" / f"{BASE}-release" / "runtime.json")
    for run in (PARENT, BASE, POOL):
        state = read(project / "runs" / run / "state.json")
        if state.get("status") != "SOURCE_SCORED" or state.get("target_reads") != 0:
            raise ValueError("Expected frozen source-only parent and source pool")
    return rt, project, root, parent_rt, parent_root, cfg, base_rt, base_root, base_cfg


PER_RECEIVER = 24
HOLDOUT_SEED = 2026120699
ARM_NAMES = ("r92_local025", "teacher025", "teacher100")


def select_source_pack(ids, receivers, excluded):
    allowed = ~np.isin(ids, excluded)
    rng = np.random.default_rng(HOLDOUT_SEED)
    groups = np.unique(receivers)
    if len(groups) != 5:
        raise ValueError("Expected five registered source receivers")
    picked = np.concatenate([rng.choice(np.flatnonzero(allowed & (receivers == rx)), PER_RECEIVER, replace=False)
                             for rx in groups])
    if len(np.unique(ids[picked])) != PER_RECEIVER * len(groups):
        raise ValueError("Expected distinct held-out physical packets")
    return ids[picked], receivers[picked]


def reader_metrics(clean_logits, observed_logits):
    if observed_logits.shape != (len(clean_logits), 2, clean_logits.shape[1]):
        raise ValueError("Expected two frozen-reader outputs for each clean source packet")
    labels = clean_logits.argmax(-1, keepdim=True)
    kl = F.kl_div(observed_logits.log_softmax(-1), clean_logits.softmax(-1)[:, None].expand_as(observed_logits),
                  reduction="none").sum(-1)
    return kl, observed_logits.argmax(-1) == labels


def score_panel(kl, hits, clean_hits, baseline, rx, eligible):
    if kl.shape != hits.shape or kl.shape != (len(rx), 2) or clean_hits.shape != rx.shape:
        raise ValueError("Mismatched held-out per-packet arrays")
    result = {}
    for name, mask in (("all", np.ones(len(rx), dtype=bool)), ("qualified", eligible), ("unqualified", ~eligible)):
        if not mask.any():
            result[name] = dict(packages=0)
            continue
        a, b = hits[mask], baseline[mask]
        diff = (a.astype(np.int8) - b.astype(np.int8)).mean(-1)
        k = rx[mask]
        rng = np.random.default_rng(HOLDOUT_SEED)
        cells = [np.flatnonzero(k == receiver) for receiver in np.unique(k)]
        draws = np.concatenate([rng.choice(cell, (1500, len(cell))) for cell in cells], axis=1)
        result[name] = dict(packages=int(mask.sum()), disturbed_views=a.size, disturbed_matches=int(a.sum()),
                            clean_matches=int(clean_hits[mask].sum()), mean_kl=float(kl[mask].mean()),
                            paired_vs_r92=shared.count_delta(a.reshape(-1), b.reshape(-1)),
                            paired_ci95_pp=np.quantile(diff[draws].mean(-1) * 100., [.025, .975]).tolist())
    return result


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
    source, ids, receivers = shared.source_access(rt, project, side)
    with np.load(project / "runs" / protocol.FIT_REF / side / "source-selection.npz", allow_pickle=False) as selected:
        prior_oracle = selected["oracle_ids"].copy()
    with np.load(project / "runs" / POOL / side / "expanded_selection.npz", allow_pickle=False) as selected:
        train_ids = selected["fit_ids"].copy()
    if len(train_ids) != 5 * protocol.LARGE_SOURCE_PER_RECEIVER or not np.isin(train_ids, ids).all():
        raise ValueError("Expected the actual own-side r60 fit selection")
    held, rx = select_source_pack(ids, receivers, np.concatenate((train_ids, prior_oracle)))
    packets = protocol.original.packets(source, held, side)
    models = {ARM_NAMES[0]: load_observation_restorer(base_root / side / "local025" / "model.pt", "cuda"),
              **{name: load_observation_restorer(parent_root / side / name / "model.pt", "cuda") for name in ARM_NAMES[1:]}}
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    n_classes = shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]

    def classify(wave):
        logits = reader(wave)
        if logits.shape != (len(wave), n_classes) or not bool(logits.isfinite().all()):
            raise FloatingPointError("Invalid same-side frozen reader scores")
        return logits

    smoke = shared.source_iq_tensor(packets[:2], "cuda")
    for model in models.values():
        teacher = classify(smoke)
        reader_metrics(teacher, classify(model(smoke.repeat_interleave(2, 0))).reshape(2, 2, n_classes))
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)
    results = {}
    for scene in SCENES:
        clean_matches = {name: [] for name in models}
        stats = {name: [[], []] for name in ("raw", *models)}
        masks = []
        for start in range(0, len(packets), shared.MICRO[side]):
            stop = min(start + shared.MICRO[side], len(packets))
            samples = [simulate_packet(packet, row, receiver, scene, i % 2 == 1,
                                       *shared.NATIVE_RF_HZ[side], cfg["sampling"], split="teacher-holdout")
                       for i, (packet, row, receiver) in enumerate(zip(packets[start:stop], held[start:stop],
                                                                      rx[start:stop], strict=True), start)]
            clean = shared.source_iq_tensor(np.stack([sample[0] for sample in samples]), "cuda")
            observed = shared.source_iq_tensor(np.stack([sample[2] for sample in samples]), "cuda").flatten(0, 1)
            clean_logits = classify(clean)
            masks.extend((clean_logits.softmax(-1).amax(-1) >= TEACHER_CONFIDENCE).tolist())
            outputs = {"raw": observed, **{name: model(observed) for name, model in models.items()}}
            for name, waves in outputs.items():
                logits = classify(waves).reshape(len(clean), 2, n_classes)
                values = reader_metrics(clean_logits, logits)
                for stored, value in zip(stats[name], values, strict=True):
                    stored.extend(value.tolist())
            for name, model in models.items():
                clean_matches[name].extend((classify(model(clean)).argmax(-1) == clean_logits.argmax(-1)).tolist())
        baseline = np.asarray(stats[ARM_NAMES[0]][1], dtype=bool)
        result = {}
        for name, (kl, hits) in stats.items():
            clean = np.asarray(clean_matches[name], dtype=bool) if name in clean_matches else np.ones(len(rx), dtype=bool)
            result[name] = score_panel(np.asarray(kl), np.asarray(hits, dtype=bool), clean, baseline,
                                       rx, np.asarray(masks, dtype=bool))
        results[scene] = result
        print("HELDOUT_TEACHER_DIAGNOSED", side, scene, len(held), flush=True)
    write(root / side / "teacher-holdout.json", dict(status="COMPLETE", source_role="held_out_U_IQ",
          source_truth_reads=0, target_reads=0, proxy="agreement_with_clean_frozen_reader",
          held_out_physical_packets=len(held), source_u_ids=held.tolist(), receiver_ids=rx.tolist(),
          views_per_packet=2, confidence=TEACHER_CONFIDENCE, results=results))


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
            result = read(root / side / "teacher-holdout.json")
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
