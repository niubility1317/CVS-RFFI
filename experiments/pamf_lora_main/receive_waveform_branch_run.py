"""Run and score the source-only shared-start restoration training branches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
import time

import torch

from experiments.cric_dura_comparison.io import read, write

from . import receive_waveform_branch_eval as evaluation
from . import receive_waveform_branch_train as training
from . import receive_waveform_diagnostics as diagnostic
from . import shared_receive_waveform_run as source


RUN = "20261206-phase1-receive-waveform-gradient-branches-lora-wisig-s2026120541-r01"
MODULE = "experiments.pamf_lora_main.receive_waveform_branch_run"
MIN_FREE_MIB = 2500


def spec(runtime):
    rt = read(runtime)
    project = Path(rt["project"])
    root = project / "runs" / RUN
    if (rt["run_id"] != RUN or Path(rt["run_root"]) != root
            or Path(rt["release_root"]) != project / "releases" / (RUN + "-release")):
        raise ValueError("Expected the immutable registered source-branch run")
    return rt, project, root


def verify_diagnostic(project):
    run = project / "runs" / diagnostic.RUN
    result = read(run / "state.json")
    expected = dict(status="SOURCE_SCORED", truth_last=True, target_reads=0,
                    r101_exact_reproduction=True, clean_identity_verified=True)
    if any(result.get(k) != value for k, value in expected.items()):
        raise ValueError("A must independently verify exact replay and clean identity before B")


@torch.no_grad()
def smoke(runtime, side):
    rt, project, _ = spec(runtime)
    source.simulator(rt)
    source.shared.prior.base.numerical_policy()
    _, parent = diagnostic.fitted_origin(project)
    source.shared.source_access(rt, project, side)
    reader = source.shared.route.joint.source_teacher(rt, side, differentiable=False)
    model = source.load_model(parent, side, "one_way")
    _, _, data = source.pairs(project, side)
    iq = data["clean"][:2].cuda()
    output = model(iq)
    logits = reader(output)
    classes = source.shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]
    if output.shape != iq.shape or logits.shape != (len(iq), classes) or not bool(logits.isfinite().all()):
        raise ValueError("Frozen same-side no-query smoke failed")
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)


def fit(runtime, side, group):
    rt, project, root = spec(runtime)
    verify_diagnostic(project)
    source.shared.prior.base.numerical_policy()
    _, _, data = source.pairs(project, side)
    _, parent = diagnostic.fitted_origin(project)
    parent_folder = Path(parent["run_root"]) / side
    preparation = read(parent_folder / "prepare.json")
    if (preparation.get("count") != len(data["clean"]) or preparation.get("pair_origin") != source.PAIR_RUN
            or preparation.get("source_role") != "U_s" or preparation.get("target_reads") != 0
            or preparation.get("source_v_reads") != 0 or preparation.get("source_truth_reads") != 0
            or preparation.get("source_fit_recognizer_reads") != 0):
        raise ValueError("Expected same-side source-U only paired alternate observations")
    alternate = torch.load(str(parent_folder / "alternate.pt"), weights_only=True, map_location="cpu", mmap=True)
    torch.cuda.reset_peak_memory_stats()
    output = root / side / group
    if group == "pretrain":
        metrics = training.pretrain(data, alternate, source.MICROBATCH[side], output)
    else:
        metrics = training.fork(group, data, alternate, source.MICROBATCH[side], root / side / "pretrain", output)
    write(output / "fit.json", dict(status="WEIGHTS_FROZEN", side=side, code_commit=rt["code_commit"],
          source_role="U_s", source_truth_reads=0, source_v_reads=0, target_reads=0, recognizer_reads=0,
          peak_allocated_bytes=torch.cuda.max_memory_allocated(), **metrics))
    print("WEIGHTS_FROZEN", side, group, flush=True)


def verify_fits(rt, root):
    for side in source.shared.WIDTH:
        for group in ("pretrain", *training.GROUPS):
            directory = root / side / group
            record = read(directory / "fit.json")
            steps = training.SNAPSHOTS[:4] if group == "pretrain" else training.SNAPSHOTS[4:]
            expected = dict(status="WEIGHTS_FROZEN", side=side, group=group, code_commit=rt["code_commit"],
                            model_seed=training.SEED, source_role="U_s", source_truth_reads=0, source_v_reads=0,
                            target_reads=0, recognizer_reads=0, steps=steps[-1])
            if (any(record.get(k) != value for k, value in expected.items())
                    or any(not (directory / f"step-{step:04d}.pt").is_file() for step in steps)):
                raise ValueError(f"{side}/{group} lacks matched frozen source-U checkpoints")


def predict(runtime, side):
    rt, project, root = spec(runtime)
    if read(root / "state.json")["status"] != "SOURCE_WEIGHTS_FROZEN":
        raise ValueError("Fixed source V prediction requires all training branches to be frozen")
    verify_fits(rt, root)
    source.simulator(rt)
    source.shared.prior.base.numerical_policy()
    evaluation.predict(rt, project, root, side)


def score(runtime):
    rt, project, root = spec(runtime)
    outcome = evaluation.score(rt, project, root)
    write(root / "scoring.json", outcome)


def child(rt, root, runtime, action, *, gpu=None, side=None, group=None):
    if gpu is not None:
        deadline = time.monotonic() + 1800.
        while source.shared.free_memory().get(gpu, 0) < MIN_FREE_MIB:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Registered GPU {gpu} lacks available memory for {side}/{action}/{group}")
            time.sleep(10.)
    command = [rt["python"], "-u", "-m", MODULE, action, str(runtime)]
    out = root
    for part in (side, group):
        if part is not None:
            out /= part
            command.append(part)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
    with (out / (action + ".log")).open("x", encoding="utf-8") as log:
        worker = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("WORKER", action, side, group, worker.pid, gpu, flush=True)
        if worker.wait():
            raise RuntimeError(f"{action}/{side}/{group} failed: {log.name}")


def dispatch(runtime):
    rt, project, root = spec(runtime)
    verify_diagnostic(project)
    cards = rt["gpus"]
    assigned = sum(cards.values(), [])
    if (set(cards) != set(source.shared.WIDTH) or any(not slot for slot in cards.values())
            or len(set(assigned)) != len(assigned)):
        raise ValueError("GPU assignments must be unique across both datasets")
    root.mkdir()
    for side in cards:
        for group in ("pretrain", *training.GROUPS):
            (root / side / group).mkdir(parents=True)
    state = root / "state.json"
    source.atomic(state, dict(status="RUNNING", target_reads=0, gpus=cards))

    def train_side(side):
        gpus = cards[side]
        child(rt, root, runtime, "smoke", gpu=gpus[0], side=side)
        child(rt, root, runtime, "fit", gpu=gpus[0], side=side, group="pretrain")

        def lane(gpu, groups):
            for group in groups:
                child(rt, root, runtime, "fit", gpu=gpu, side=side, group=group)

        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            jobs = [pool.submit(lane, gpu, training.GROUPS[i::len(gpus)]) for i, gpu in enumerate(gpus)]
            for job in jobs:
                job.result()

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(train_side, cards))
        verify_fits(rt, root)
        source.atomic(state, dict(status="SOURCE_WEIGHTS_FROZEN", target_reads=0))
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(child, rt, root, runtime, "predict", side=side, gpu=gpus[0])
                    for side, gpus in cards.items()]
            for job in jobs:
                job.result()
        for side in cards:
            evaluation.frozen(rt, root, side)
        source.atomic(state, dict(status="PREDICTIONS_FROZEN", target_reads=0))
        child(rt, root, runtime, "score")
        result = read(root / "scoring.json")
        source.atomic(state, dict(status="SOURCE_SCORED", target_reads=0, truth_last=True, **result))
    except (OSError, ValueError, RuntimeError) as error:
        source.atomic(state, dict(status="TECHNICAL_FAILURE", target_reads=0, reason=str(error)))
        raise


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "frozen_sources", "python", "gpus")}
    project = PurePosixPath(rt["project"])
    releases, runs = project / "releases", project / "runs"
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), run_root=str(runs / RUN),
              release_root=str(releases / (RUN + "-release")), external_releases=list(map(str, (
                  runs / diagnostic.RUN, runs / source.RUN, runs / source.PAIR_RUN, runs / source.RECOVERY_RUN))))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("smoke", "fit", "predict", "score", "dispatch", "publish"):
        entry = actions.add_parser(name)
        if name == "publish":
            for key in ("repo", "output", "context", "ssh-config"):
                entry.add_argument("--" + key, type=Path, required=True)
        else:
            entry.add_argument("runtime", type=Path)
            if name in ("smoke", "fit", "predict"):
                entry.add_argument("side", choices=tuple(source.shared.WIDTH))
            if name == "fit":
                entry.add_argument("group", choices=("pretrain", *training.GROUPS))
    opts = vars(parser.parse_args())
    action = opts.pop("action")
    dict(smoke=smoke, fit=fit, predict=predict, score=score, dispatch=dispatch, publish=publish)[action](**opts)


if __name__ == "__main__":
    main()
