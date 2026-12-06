"""Run three-seed Full/Main confirmation only for arms promoted on both source panels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write

from . import observation_gain_formal as historical
from . import observation_gain_formal_acceptance as acceptance
from . import shared_receive_waveform_run as source
from .shared_receive_waveform import ARMS
from .shared_receive_waveform_train import fit


MODULE = "experiments.pamf_lora_main.shared_receive_waveform_formal"
SEEDS = (source.SEED, 2026120316, 2026120317)
PARTS = {
    name: (dataset, members) for name, (dataset, _, members) in historical.PARTS.items()
}
prediction = historical.prediction
scoring = historical.scoring


def run_id(arm):
    return f"20261206-phase1-shared-receive-{arm.replace('_', '-')}-formal-m6-r01"


def source_runtime(project, arm):
    rt_path = project / "releases" / (source.RECOVERY_RUN + "-release") / "runtime.json"
    rt, _, root = source.spec(rt_path)
    state = read(root / "state.json")
    if (state.get("status") != "SOURCE_SCORED" or state.get("truth_last") is not True
            or state.get("target_reads") != 0 or arm not in state.get("advance", ())
            or not all(state["passes"][side].get(arm) is True for side in source.shared.WIDTH)):
        raise ValueError("Formal prediction requires source-only promotion on both datasets")
    return rt


def train_seed(rt, side):
    project = Path(rt["project"])
    prior = source.weight_origin(source_runtime(project, rt["arm"]))
    _, _, data = source.pairs(project, side)
    alt_path = Path(prior["run_root"]) / side / "alternate.pt"
    alternate = torch.load(str(alt_path), weights_only=True, map_location="cpu", mmap=True)
    source.shared.prior.base.numerical_policy()
    torch.cuda.reset_peak_memory_stats()
    net, metrics = fit(rt["arm"], rt["seed"], data, alternate, source.MICROBATCH[side])
    output = Path(rt["run_root"]) / "fit" / side / rt["arm"]
    output.mkdir(parents=True)
    with (output / "model.pt").open("xb") as stream:
        torch.save(net.state_dict(), stream)
    write(output / "fit.json", dict(status="WEIGHTS_FROZEN", code_commit=rt["code_commit"], side=side,
          arm=rt["arm"], seed=rt["seed"], source_role="U_s", target_reads=0, source_v_reads=0,
          source_truth_reads=0, recognizer_reads=0, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
          **metrics))


def checkpoint(rt, dataset):
    prior = source_runtime(Path(rt["project"]), rt["arm"])
    location = source.weight_origin(prior) if rt["seed"] == source.SEED else dict(
        rt, run_root=str(Path(rt["run_root"]) / "fit"))
    return source.load_model(location, dataset, rt["arm"], seed=rt["seed"])


@contextmanager
def identities(rt):
    old = prediction.RUN, prediction.source_run.RUN, prediction.load_candidate, scoring.formal.PARENT
    candidate = rt["candidate"]
    prediction.RUN = rt["run_id"]
    prediction.source_run.RUN = candidate
    prediction.load_candidate = lambda project, dataset: checkpoint(rt, dataset)
    scoring.formal.PARENT = candidate
    try:
        yield
    finally:
        prediction.RUN, prediction.source_run.RUN, prediction.load_candidate, scoring.formal.PARENT = old


def predict_seed(runtime, rt, part):
    dataset, members = PARTS[part]
    options = dict(part=(part, members), batch_size=historical.BATCH[dataset])
    with identities(rt):
        if dataset == "lora":
            with historical.lora_renderer(rt) as render:
                prediction.worker(runtime, dataset, render_lora=render, **options)
        else:
            prediction.worker(runtime, dataset, **options)


def assemble(rt):
    root, project = Path(rt["run_root"]), Path(rt["project"])
    for part, (dataset, members) in PARTS.items():
        path = root / "candidate" / dataset / f"{part}.json"
        if read(path) != dict(status="CANDIDATE_PREDICTIONS_FROZEN", candidate=rt["candidate"],
                              dataset=dataset, truth_read=False, members=list(members)):
            raise ValueError("Expected all registered target shards before assembly")
    for dataset in source.shared.WIDTH:
        write(root / "candidate" / dataset / "complete.json",
              dict(status="CANDIDATE_PREDICTIONS_FROZEN", candidate=rt["candidate"], dataset=dataset, truth_read=False))
    with identities(rt):
        prediction.assemble(root, project)
    write(root / "state.json", dict(status="ALL_FORMAL_PREDICTIONS_FROZEN", target_truth_read=False))


def score_seed(rt, dataset, output, lora_data=None):
    original = scoring.summarize

    def summarize(pred, labels, receivers, days, modes):
        results = original(pred, labels, receivers, days, modes)
        hits = pred == labels[None, None, :]
        first, second = [modes.index(name) for name in (
            "real_gain", "dura_v1" if dataset == "wisig" else "lora_r69_adapt")]
        extra = (hits[:, -1] & ~hits[:, first] & ~hits[:, second]).sum(-1)
        results["overall"]["repaired_both_controls_wrong"] = dict(zip(prediction.formal.VIEWS, extra.tolist(), strict=True))
        return results

    scoring.summarize = summarize
    try:
        with identities(rt):
            if dataset == "lora":
                scoring.score_lora(Path(rt["run_root"]), lora_data, Path(rt["exposure_file"]), output)
            else:
                scoring.score_wisig(Path(rt["run_root"]), Path(rt["project"]), Path(rt["exposure_file"]), output)
    finally:
        scoring.summarize = original
    limits = read(source.protocol.original.RECIPE)["formal"]
    verdict = acceptance.assess(read(output / "scores.json"), limits, source=rt["candidate"], seed=rt["seed"])
    if dataset == "wisig":
        score = read(output / "scores.json")["results"]["all_registered"]
        verdict["rx_14_7_low_suburban"] = score["by_receiver"].get("14-7", {}).get("paired", {}).get(
            "dura_v1", {}).get("practical_low_suburban")
    write(output / "acceptance.json", verdict)


def worker(tag, runtime, key, gpu):
    rt = read(runtime)
    side = PARTS[key][0] if tag == "predict" else key
    if gpu is not None and source.shared.free_memory().get(gpu, 0) < source.MIN_FREE_MIB[side]:
        raise RuntimeError(f"GPU {gpu} lacks the preregistered free memory for {tag}/{key}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
    log_path = Path(rt["run_root"]) / f"{tag}-{key}.log"
    with log_path.open("x", encoding="utf-8") as log:
        command = [sys.executable, "-u", "-m", MODULE, tag, str(runtime), key]
        process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("FORMAL_WORKER", tag, key, rt["seed"], process.pid, gpu, flush=True)
        if process.wait():
            raise RuntimeError(f"{tag}/{key} failed: {log_path}")


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt["run_root"]), Path(rt["project"])
    if (root != project / "runs" / run_id(rt["arm"]) or rt["run_id"] != run_id(rt["arm"])
            or set(rt["gpus"]) != set(PARTS) or len(set(rt["gpus"].values())) != len(PARTS)):
        raise ValueError("Expected one registered immutable formal experiment with four GPU slots")
    source_runtime(project, rt["arm"])
    root.mkdir()
    atomic = source.atomic
    state = root / "state.json"
    runtimes = []
    try:
        atomic(state, dict(status="RUNNING", seeds=list(SEEDS), target_truth_read=False))
        for seed in SEEDS:
            row = root / f"s{seed}"
            row.mkdir()
            trial = dict(rt, seed=seed, candidate=f"{source.RECOVERY_RUN}/{rt['arm']}/s{seed}", run_root=str(row))
            config = row / "runtime.json"
            write(config, trial)
            runtimes.append(config)
            if seed != source.SEED:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    jobs = [pool.submit(worker, "train", config, side, rt["gpus"][f"{side}-0"])
                            for side in source.shared.WIDTH]
                    for job in jobs:
                        job.result()
            with ThreadPoolExecutor(max_workers=len(PARTS)) as pool:
                jobs = [pool.submit(worker, "predict", config, part, rt["gpus"][part]) for part in PARTS]
                for job in jobs:
                    job.result()
            assemble(trial)
        atomic(state, dict(status="ALL_FORMAL_PREDICTIONS_FROZEN", seeds=list(SEEDS), target_truth_read=False))
        for config in runtimes:
            worker("score-wisig", config, "wisig", None)
        atomic(state, dict(status="WISIG_SCORED", seeds=list(SEEDS), local_lora_score_pending=True))
    except (ValueError, RuntimeError, OSError) as error:
        atomic(state, dict(status="FAILED", reason=str(error)))
        raise


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources", "gpus", "arm")}
    project = PurePosixPath(rt["project"])
    releases, runs = project / "releases", project / "runs"
    exposure = project / "local_artifacts" / "shared_exposed_complementarity_20261129" / "formal_exposure.json"
    name = run_id(rt["arm"])
    required = (runs / source.RECOVERY_RUN, releases / (source.RECOVERY_RUN + "-release"), runs / prediction.BASELINE,
                releases / "20261122-phase1-lora-full-aligned-data-r01-release" / "data" / "target",
                runs / "20261123-phase1-wisig-r69-paired-main-m6-r01", exposure)
    rt.update(run_id=name, runner=MODULE, code_commit=release_commit(repo), cpu_workers=2,
              run_root=str(runs / name), release_root=str(releases / (name + "-release")),
              exposure_file=str(exposure), external_releases=list(map(str, required)))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("dispatch", "train", "predict", "score-wisig", "score-lora", "publish"):
        command = subs.add_parser(action)
        if action == "publish":
            for key in ("repo", "output", "context", "ssh-config"):
                command.add_argument("--" + key, type=Path, required=True)
        else:
            command.add_argument("runtime", type=Path)
        if action in ("train", "predict", "score-wisig"):
            command.add_argument("key", choices=tuple(PARTS) if action == "predict" else tuple(source.shared.WIDTH))
        if action == "score-lora":
            for key in ("predictions", "dataset", "exposure-file", "output"):
                command.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.action == "publish":
        publish(args.repo, args.output, args.context, args.ssh_config)
    elif args.action == "dispatch":
        dispatch(args.runtime)
    else:
        rt = read(args.runtime)
        if rt["seed"] not in SEEDS or rt["arm"] not in ARMS:
            raise ValueError("Unexpected formal arm or seed")
        if args.action == "train":
            train_seed(rt, args.key)
        elif args.action == "predict":
            predict_seed(args.runtime, rt, args.key)
        elif args.action == "score-wisig":
            parent_state = read(Path(rt["run_root"]).parent / "state.json")
            if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or parent_state["status"] != "ALL_FORMAL_PREDICTIONS_FROZEN":
                raise ValueError("CPU truth access requires every target prediction to be frozen")
            score_seed(rt, "wisig", Path(rt["run_root"]) / "wisig-score")
        else:
            if read(args.predictions.parent / "state.json")["status"] not in ("ALL_FORMAL_PREDICTIONS_FROZEN", "WISIG_SCORED"):
                raise ValueError("LoRa scoring requires the completed three-seed prediction barrier")
            score_seed(dict(rt, run_root=str(args.predictions), exposure_file=str(args.exposure_file)),
                       "lora", args.output, args.dataset)


if __name__ == "__main__":
    main()
