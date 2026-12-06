"""Release and evaluate the LoRa and WiSig C interventions on N607."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess

import torch

from experiments.cric_dura_comparison.io import read, write

from . import receive_waveform_branch_eval as branch_eval
from . import receive_waveform_branch_run as branch_run
from . import receive_waveform_branch_train as branch_train
from . import receive_waveform_c_evaluation as evaluation
from . import receive_waveform_c_gain as gain
from . import receive_waveform_c_prior as prior
from . import shared_receive_waveform_run as source
from .receive_waveform_diagnostics import fitted_origin
from .shared_receive_waveform import SharedReceiveWaveform


RUN = "20261207-phase1-receive-waveform-c-lora-wisig-s2026120541-r01"
MODULE = "experiments.pamf_lora_main.receive_waveform_c_run"
PARENT_COMMIT = "1bf4129dc491d33e1e54587e4b426e2336cc95ad"
GROUPS = {"lora": gain.MODES, "wisig": ("constrained",)}
MIN_FREE_MIB = {"lora": 3500, "wisig": 3000}


def spec(runtime):
    rt = read(runtime)
    project = Path(rt["project"])
    root = project / "runs" / RUN
    if (rt["run_id"] != RUN or Path(rt["run_root"]) != root
            or Path(rt["release_root"]) != project / "releases" / (RUN + "-release")):
        raise ValueError("Expected the immutable registered C run")
    return rt, project, root


def previous(project):
    path = project / "releases" / (branch_run.RUN + "-release") / "runtime.json"
    runtime, _, root = branch_run.spec(path)
    state = read(root / "state.json")
    if (runtime["code_commit"] != PARENT_COMMIT or state.get("status") != "SOURCE_SCORED"
            or state.get("truth_last") is not True or state.get("target_reads") != 0):
        raise ValueError("Expected same-side B weights with independently verified source-only lineage")
    branch_run.verify_fits(runtime, root)
    return runtime, root


def fixed_controls(parent, side):
    group = "front" if side == "lora" else "frozen"
    model = SharedReceiveWaveform("one_way").cuda().eval()
    model.load_state_dict(torch.load(parent / side / group / "step-1280.pt", map_location="cpu", weights_only=True))
    return model


def training_pairs(project, side):
    _, _, data = source.pairs(project, side)
    _, original = fitted_origin(project)
    folder = Path(original["run_root"]) / side
    proof = read(folder / "prepare.json")
    needed = dict(source_role="U_s", pair_origin=source.PAIR_RUN, count=len(data["clean"]), source_truth_reads=0,
                  source_v_reads=0, target_reads=0, source_fit_recognizer_reads=0)
    if any(proof.get(key) != value for key, value in needed.items()):
        raise ValueError("Expected the exact original source-U paired cache")
    alternate = torch.load(str(folder / "alternate.pt"), map_location="cpu", weights_only=True, mmap=True)
    return data, alternate


@torch.no_grad()
def smoke(runtime, side):
    rt, project, _ = spec(runtime)
    source.simulator(rt)
    shared = source.shared
    shared.prior.base.numerical_policy()
    _, parent = previous(project)
    control = fixed_controls(parent, side)
    shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    _, _, data = source.pairs(project, side)
    iq = data["clean"][:2].cuda()
    if side == "lora":
        candidate = gain.WithdrawableGain("withdraw", control).cuda().eval()
    else:
        candidate = prior.ConstrainedPriorRestorer().cuda().eval()
        candidate.load_state_dict(control.state_dict())
    assert evaluation.exact_identity({evaluation.CANDIDATE[side]: candidate}, side, iq) == 0.
    branch_eval._classify(reader, candidate(iq), branch_eval._class_count(side))
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)


def fit(runtime, side, group):
    rt, project, root = spec(runtime)
    if group not in GROUPS[side]:
        raise ValueError("Unsupported side and C training arm")
    shared = source.shared
    shared.prior.base.numerical_policy()
    _, parent = previous(project)
    data, alternate = training_pairs(project, side)
    out = root / side / group
    torch.cuda.reset_peak_memory_stats()
    if side == "lora":
        metrics = gain.fit(group, fixed_controls(parent, side), data, alternate, out)
    else:
        metrics = prior.fit(data, alternate, source.MICROBATCH[side], parent / side / "pretrain", out)
    if metrics.get("updates") != 960:
        raise ValueError("Expected exactly 960 matched C updates")
    write(out / "fit.json", dict(status="WEIGHTS_FROZEN", side=side, arm=group, code_commit=rt["code_commit"],
          parent_commit=PARENT_COMMIT, source_role="U_s", source_truth_reads=0, source_v_reads=0, target_reads=0,
          recognizer_reads=0, peak_allocated_bytes=torch.cuda.max_memory_allocated(), **metrics))
    print("C_WEIGHTS_FROZEN", side, group, flush=True)


def weights_path(root, side, arm):
    return root / side / arm / ("model.pt" if side == "lora" else "step-1280.pt")


def verify_fits(rt, root, side):
    for arm in GROUPS[side]:
        proof = read(root / side / arm / "fit.json")
        required = dict(status="WEIGHTS_FROZEN", side=side, arm=arm, code_commit=rt["code_commit"],
                        parent_commit=PARENT_COMMIT, source_role="U_s", source_truth_reads=0, source_v_reads=0,
                        target_reads=0, recognizer_reads=0, updates=960)
        if any(proof.get(key) != value for key, value in required.items()) or not weights_path(root, side, arm).is_file():
            raise ValueError("Expected complete fixed source-only C weights")


def predict(runtime, side):
    rt, project, root = spec(runtime)
    source.simulator(rt)
    source.shared.prior.base.numerical_policy()
    verify_fits(rt, root, side)
    old, parent = previous(project)
    history = branch_eval.frozen(old, parent, side)
    if side == "lora":
        models = {name: gain.WithdrawableGain(name).cuda().eval() for name in GROUPS[side]}
    else:
        models = dict(free=fixed_controls(parent, side), constrained=prior.ConstrainedPriorRestorer().cuda().eval())
    for name in GROUPS[side]:
        models[name].load_state_dict(torch.load(weights_path(root, side, name), map_location="cpu", weights_only=True))
    if side == "wisig":
        state = models["free"].state_dict()
        new = models["constrained"].state_dict()
        if any(not torch.equal(new[key], value) for key, value in state.items()
               if key.split(".", 1)[0] in branch_train.FRONT_MODULES):
            raise ValueError("WiSig must preserve the exact B1 front-end weights")
    evaluation.predict(rt, project, root, side, models, history)


def score(runtime):
    rt, project, root = spec(runtime)
    decision = evaluation.score(rt, project, root)
    write(root / "scoring.json", decision)


def child(rt, root, runtime, action, *, gpu=None, side=None, group=None):
    if gpu is not None and source.shared.free_memory().get(gpu, 0) < MIN_FREE_MIB[side]:
        raise RuntimeError(f"GPU {gpu} lacks registered free memory for {side}/{action}/{group}")
    args = [rt["python"], "-u", "-m", MODULE, action, str(runtime)]
    folder = root
    for value in (side, group):
        if value is not None:
            folder /= value
            args.append(value)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
    with (folder / (action + ".log")).open("x", encoding="utf-8") as log:
        process = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print(f"WORKER {action} {side} {group} {process.pid} {gpu}", flush=True)
        if process.wait():
            raise RuntimeError(f"{side}/{action}/{group} failed: {log.name}")


def dispatch(runtime):
    rt, project, root = spec(runtime)
    previous(project)
    gpus = rt["gpus"]
    free = source.shared.free_memory()
    if (set(gpus) != set(GROUPS) or any(len(cards) != len(GROUPS[side]) for side, cards in gpus.items())
            or len(set(sum(gpus.values(), []))) != sum(len(cards) for cards in gpus.values())
            or any(free.get(gpu, 0) < MIN_FREE_MIB[side] for side, cards in gpus.items() for gpu in cards)):
        raise ValueError("Expected distinct GPUs with registered memory capacity")
    root.mkdir()
    for side, groups in GROUPS.items():
        for group in groups:
            (root / side / group).mkdir(parents=True)
    state = root / "state.json"
    source.atomic(state, dict(status="RUNNING", target_reads=0, gpus=gpus))

    def run_side(side):
        cards = gpus[side]
        child(rt, root, runtime, "smoke", side=side, gpu=cards[0])
        with ThreadPoolExecutor(max_workers=len(cards)) as pool:
            jobs = [pool.submit(child, rt, root, runtime, "fit", side=side, group=group, gpu=gpu)
                    for group, gpu in zip(GROUPS[side], cards, strict=True)]
            for job in jobs:
                job.result()
        child(rt, root, runtime, "predict", side=side, gpu=cards[0])

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run_side, GROUPS))
        for side in GROUPS:
            evaluation.frozen(rt, root, side)
        source.atomic(state, dict(status="PREDICTIONS_FROZEN", target_reads=0))
        child(rt, root, runtime, "score")
        decision = read(root / "scoring.json")
        source.atomic(state, dict(status="SOURCE_SCORED", target_reads=0, truth_last=True, **decision))
    except (OSError, ValueError, RuntimeError) as error:
        source.atomic(state, dict(status="TECHNICAL_FAILURE", target_reads=0, reason=str(error)))
        raise


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    config = read(context)
    rt = {key: config[key] for key in ("project", "python", "frozen_sources", "gpus")}
    project = PurePosixPath(rt["project"])
    releases, runs = project / "releases", project / "runs"
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), run_root=str(runs / RUN),
              release_root=str(releases / (RUN + "-release")), external_releases=list(map(str, (
                  runs / branch_run.RUN, releases / (branch_run.RUN + "-release"), runs / source.RUN, runs / source.PAIR_RUN))))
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
                entry.add_argument("side", choices=tuple(GROUPS))
            if name == "fit":
                entry.add_argument("group")
    values = vars(parser.parse_args())
    name = values.pop("action")
    dict(smoke=smoke, fit=fit, predict=predict, score=score, dispatch=dispatch, publish=publish)[name](**values)


if __name__ == "__main__":
    main()
