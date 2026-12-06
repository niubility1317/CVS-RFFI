"""Source-U-only diagnostic of timing-feature separability, without identity labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import tensor
from . import observation_gain_clean_source as protocol
from .observation_gain import load_observation_restorer, rms

RUN = "20261206-diagnostic-timing-separability-lora-wisig-s2026120541-r69"
PARENT = "20261206-phase1-balanced-timing-lora-wisig-s2026120541-r67"
POOL = "20261206-phase1-expanded-source-lora-wisig-s2026120541-r60"
MODULE = "experiments.pamf_lora_main.observation_gain_timing_separability_probe"
read, write, atomic, shared = protocol.read, protocol.write, protocol.atomic, protocol.shared


def split_indices(receivers, scenes, causal, seed):
    if not (len(receivers) == len(scenes) == len(causal)):
        raise ValueError("Mismatched source packet metadata")
    rng = np.random.default_rng(seed)
    train, held = [], []
    for rx in np.unique(receivers):
        for scene in np.unique(scenes):
            for state in (False, True):
                group = np.flatnonzero((receivers == rx) & (scenes == scene) & (causal == state))
                if len(group) < 5:
                    raise ValueError("Insufficient physical packets in a source stratum")
                perm = rng.permutation(group)
                cut = max(1, round(len(group) * .2))
                held.extend(perm[:cut])
                train.extend(perm[cut:])
    train, held = np.asarray(train, dtype=np.int64), np.asarray(held, dtype=np.int64)
    if len(np.intersect1d(train, held)) or len(train) + len(held) != len(receivers):
        raise ValueError("Source train and holdout packet split overlap")
    return train, held


def evaluate(logits, labels):
    prediction = logits >= 0
    target = labels.bool()
    if not bool(target.any() and (~target).any()):
        raise ValueError("Both simulated timing groups are required")
    sensitivity = float(prediction[target].float().mean())
    specificity = float((~prediction[~target]).float().mean())
    return dict(n=len(labels), positive=int(target.sum()), sensitivity=sensitivity, specificity=specificity,
                balanced_accuracy=(sensitivity + specificity) / 2,
                bce=float(F.binary_cross_entropy_with_logits(logits, labels)),
                lag_absolute_error_median=float(torch.median((24. * logits.sigmoid() - 24. * labels).abs())))


def fit_probe(features, labels, train, held, hidden, seed):
    mean, std = features[train].mean(0), features[train].std(0).clamp_min(1e-4)
    x = (features - mean) / std
    torch.manual_seed(seed)
    net = (nn.Linear(x.shape[1], 1) if not hidden else
           nn.Sequential(nn.Linear(x.shape[1], 20), nn.SiLU(), nn.Linear(20, 1)))
    optimizer = torch.optim.Adam(net.parameters(), lr=.01)
    for _ in range(300):
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(net(x[train]).squeeze(-1), labels[train])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = net(x[held]).squeeze(-1)
    return logits


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    if rt["run_id"] != RUN or root != project / "runs" / RUN:
        raise ValueError("Expected immutable timing separability diagnostic")
    for run in (PARENT, POOL):
        if read(project / "runs" / run / "state.json")["status"] != "SOURCE_SCORED":
            raise ValueError("Expected completed same-side source-only parents")
    return rt, project, root


def diagnose(runtime, side):
    rt, project, root = spec(runtime)
    torch.set_num_threads(2)
    _, legal_ids, _ = shared.source_access(rt, project, side)
    pool = project / "runs" / POOL / side
    with np.load(pool / "expanded_selection.npz", allow_pickle=False) as saved:
        ids, rx, scenes, causal = (saved[k].copy() for k in ("fit_ids", "fit_rx", "scenes", "causal"))
    if len(ids) != 12800 or len(np.unique(ids)) != len(ids) or not np.isin(ids, legal_ids).all():
        raise ValueError("Invalid same-side source-U packet pool")
    train_np, held_np = split_indices(rx, scenes, causal, 2026120569)
    train = tensor(train_np, "cpu")
    held = tensor(held_np, "cpu")
    data = torch.load(str(pool / "expanded_pairs.pt"), weights_only=True, mmap=True, map_location="cpu")
    model = load_observation_restorer(project / "runs" / PARENT / side / "timing4" / "model.pt")
    captured = []
    hook = model.timing.net.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    try:
        with torch.no_grad():
            for batch in data["observed"][:, 0].split(128):
                model.timing(batch / rms(batch))
    finally:
        hook.remove()
    features = torch.cat(captured)
    if features.shape != (len(ids), 12) or not bool(features.isfinite().all()):
        raise ValueError("Unexpected timing features")
    labels = torch.tensor(causal.tolist(), dtype=torch.float32)
    with torch.no_grad():
        frozen = model.timing.net(features[held]).squeeze(-1)
    candidates = {"frozen_joint_model": evaluate(frozen, labels[held])}
    for name, hidden in (("linear", False), ("mlp20", True)):
        logits = fit_probe(features, labels, train, held, hidden, 2026120569)
        candidates[name] = evaluate(logits, labels[held])
    write(root / side / "separability.json", dict(status="COMPLETE", source_role="U_s_only", target_reads=0,
          tx_truth_reads=0, restorer_training=False, diagnostic_timing_probe_fitted=True,
          train_physical_packets=len(train), heldout_physical_packets=len(held), disjoint_physical_ids=True,
          frozen_model_pool_exposure="The r67 model trained by sampling this entire U pool; this holdout was not excluded.",
          probe_holdout_exposure="Only linear and MLP probes exclude the held-out packets during fitting.",
          features=12, comparison=candidates))
    print("TIMING_SEPARABILITY_DIAGNOSED", side, len(train), len(held), flush=True)


def child(runtime, root, side):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with (root / side / "diagnose.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-u", "-m", MODULE, "diagnose", str(runtime), side],
                                   env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("WORKER", side, process.pid, flush=True)
        if process.wait():
            raise RuntimeError(f"{side} timing separability diagnostic failed")


def dispatch(runtime):
    rt, project, root = spec(runtime)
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
            data = read(root / side / "separability.json")
            if data["status"] != "COMPLETE" or data["target_reads"] or data["tx_truth_reads"]:
                raise ValueError("Incomplete source-only diagnostic")
    except (OSError, ValueError, RuntimeError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    atomic(root / "state.json", dict(status="COMPLETE", target_reads=0, tx_truth_reads=0))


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
