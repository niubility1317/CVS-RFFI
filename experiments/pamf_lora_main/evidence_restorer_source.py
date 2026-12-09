"""Train and score native IQ recovery candidates on only the registered source split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
from time import perf_counter

import numpy as np
import torch

from .evidence_restorers import METHODS, Restorer
from .r168_shared_source_run import (
    REFERENCE, SIDES, VIEWS, atomic, bind_simulator, classify, iq, read, replay,
    scoring_reader, shared, source_u, write,
)

RUN = "20261209-phase1-evidence-iq-lora-wisig-s2026120901-r01"
MODULE = "experiments.pamf_lora_main.evidence_restorer_source"
POOL = replay.protocol.LARGE_SOURCE_RUN
SEED = 2026120901
NATIVE_LENGTH = {"lora": 8192, "wisig": 256}
BATCH = 8
STEPS = 6400
LR = 0.001
CONTROLS = ("raw", "tcn_coarse", "fixed_real_dose")
MODES = (*CONTROLS, *METHODS)
PANEL_SIZE = 600
STRONG_SOURCE = {
    "lora": {"clean": "full", "practical_low_suburban": "half_strength_merge", "practical_low_urban": "full"},
    "wisig": {"clean": "raw", "practical_low_suburban": "full", "practical_low_urban": "half_strength_merge"},
}


def check_runtime(rt):
    project = Path(rt["project"])
    keys = (rt["run_id"], Path(rt["run_root"]), Path(rt["release_root"]))
    expected = (RUN, project / "runs" / RUN, project / "releases" / f"{RUN}-release")
    if keys != expected or set(rt["gpus"]) != set(SIDES):
        raise ValueError("Unexpected source-only run identity or GPU routing")


def source_bank(rt, side):
    folder = Path(rt["project"]) / "runs" / POOL
    if read(folder / "state.json").get("status") != "SOURCE_SCORED":
        raise ValueError("The registered expanded source-U cache must be complete")
    _, legal_ids, legal_rx = shared.source_access(rt, Path(rt["project"]), side)
    legal = dict(zip(legal_ids.tolist(), legal_rx.tolist(), strict=True))
    with np.load(folder / side / "expanded_selection.npz", allow_pickle=False) as data:
        ids, rx, causal = (data[k] for k in ("fit_ids", "fit_rx", "causal"))
    n = 5 * replay.protocol.LARGE_SOURCE_PER_RECEIVER
    if len(ids) != n or len(np.unique(ids)) != n or any(
        legal.get(pid) != receiver for pid, receiver in zip(ids.tolist(), rx.tolist(), strict=True)
    ):
        raise ValueError("Expanded fit pairs must all be legal source-U physical IDs")
    bank = torch.load(str(folder / side / "expanded_pairs.pt"), weights_only=True, mmap=True, map_location="cpu")
    for key, shape in {
        "clean": (n, NATIVE_LENGTH[side]),
        "reference": (n, NATIVE_LENGTH[side]),
        "signal": (n, NATIVE_LENGTH[side]),
        "observed": (n, 2, NATIVE_LENGTH[side]),
    }.items():
        if bank[key].shape != shape or bank[key].dtype != torch.complex64:
            raise ValueError(f"Expanded source-U bank has an incompatible {key}")
    if bank["causal"].tolist() != causal.tolist():
        raise ValueError("Expanded source-U timing metadata differs from the registered bank")
    return bank, ids


def panel(project, side):
    folder = project / "runs" / REFERENCE
    state = read(folder / "state.json")
    if (state.get("status"), state.get("target_reads")) != ("SOURCE_SCORED", 0):
        raise ValueError("The existing R168 source-only panel must be complete")
    with np.load(folder / side / "predictions.npz", allow_pickle=False) as data:
        ids, rx, day = (data[key] for key in ("ids", "rx", "day"))
    if len(ids) != PANEL_SIZE or len(np.unique(ids)) != PANEL_SIZE or len(np.unique(rx)) != 5:
        raise ValueError("The source validation panel must contain the registered 600 physical packets")
    return ids, rx, day


def bank_batches(bank):
    generator = torch.Generator().manual_seed(SEED + 1)
    used = torch.randperm(len(bank["clean"]), generator=generator)
    for step in range(STEPS):
        start = step * BATCH % len(used)
        if start == 0 and step:
            used = torch.randperm(len(used), generator=generator)
        pick = used[start:start + BATCH]
        twin = torch.randint(2, (BATCH,), generator=generator)
        received = bank["observed"][pick, twin].cuda()
        aligned = bank["reference"][pick].cuda()
        signal = bank["signal"][pick].cuda()
        clean = bank["clean"][pick[:2]].cuda()
        yield (torch.cat((received, clean)), torch.cat((aligned, clean)), torch.cat((signal, clean)))


@torch.no_grad()
def smoke(rt, side):
    bind_simulator(rt)
    reader = scoring_reader(rt, side)
    packets, _, _ = source_u(rt, side, 1)
    p = iq(packets[:2])
    for method in METHODS:
        y = Restorer(method).cuda().eval()(p, side)
        if y.shape != p.shape or y.dtype != p.dtype or not bool(torch.isfinite(y).all()):
            raise ValueError(f"Invalid native recovery interface for {method}")
        classify(reader, y, side)
    print("REAL_CHECKPOINT_SOURCE_U_NO_QUERY_SMOKE_PASS", side, p.shape[-1], flush=True)


def fit(rt, side, method):
    bind_simulator(rt)
    root = Path(rt["run_root"]) / side / method
    root.mkdir()
    torch.manual_seed(SEED)
    bank, fit_ids = source_bank(rt, side)
    model = Restorer(method).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=LR / 10)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    trace = torch.empty(STEPS, device="cuda")
    for step, (received, clean, noiseless) in enumerate(bank_batches(bank)):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(received, clean, noiseless, side)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        trace[step] = loss.detach()
        if (step + 1) % 200 == 0:
            print("SOURCE_FIT", side, method, step + 1, STEPS,
                  float(trace[step - 199:step + 1].mean()), flush=True)
    torch.cuda.synchronize()
    np.save(root / "loss.npy", trace.cpu().numpy(), allow_pickle=False)
    proof = dict(status="WEIGHTS_FROZEN", method=method, side=side, commit=rt["code_commit"],
                 seed=SEED, steps=STEPS, paired_batch=BATCH, identity_batch=2, source_u_packets=len(fit_ids),
                 source_truth_reads=0, target_reads=0, train_seconds=perf_counter() - start,
                 parameters=sum(p.numel() for p in model.parameters()),
                 peak_memory_bytes=torch.cuda.max_memory_allocated())
    with (root / "final.pt").open("xb") as stream:
        torch.save(model.state_dict(), stream)
    write(root / "fit.json", proof)
    print("WEIGHTS_FROZEN", side, method, flush=True)


def control_predictions(project, side, ids, rx, day):
    protocol = replay.protocol
    original = protocol.original
    source = project / "runs" / protocol.READOUT_REF
    folder = source / side
    if read(source / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected completed frozen historical source controls")
    cids, crx, cday, decisions, *_ = original.frozen_predictions(
        folder, read(folder / "prediction.json")["commit"], read(original.RECIPE),
        fitted=project / "runs" / protocol.FIT_REF / side, fit_code=original.FIT_COMMIT,
    )
    if not all(np.array_equal(a, b) for a, b in zip((ids, rx, day), (cids, crx, cday), strict=True)):
        raise ValueError("The source controls and new panel do not have the same physical IDs")
    names = (*original.CONTROLS, *original.READOUTS)
    return {view: decisions[i, [names.index("raw"), names.index(STRONG_SOURCE[side][view])]]
            for i, view in enumerate(original.VIEWS)}


@torch.no_grad()
def predict(rt, side):
    bind_simulator(rt)
    root, project = Path(rt["run_root"]), Path(rt["project"])
    reader = scoring_reader(rt, side)
    models = {}
    for method in METHODS:
        folder = root / side / method
        fit_proof = read(folder / "fit.json")
        if (fit_proof["status"], fit_proof["steps"], fit_proof["commit"], fit_proof["method"],
            fit_proof["side"], fit_proof["target_reads"], fit_proof["source_truth_reads"]) != (
                "WEIGHTS_FROZEN", STEPS, rt["code_commit"], method, side, 0, 0):
            raise ValueError(f"Expected the same-run frozen final weight for {method}")
        model = Restorer(method).cuda().eval()
        model.load_state_dict(torch.load(folder / "final.pt", map_location="cuda", weights_only=True))
        models[method] = model
    ids, rx, day = panel(project, side)
    controls = control_predictions(project, side, ids, rx, day)
    clean, render = replay.replay_inputs(project, side, ids, rx, day)
    rows, errors, effects = [], [], []
    size = 8 if side == "lora" else 32
    for scene in VIEWS:
        decisions, wave_errors, edits = [], [], []
        for start in range(0, len(ids), size):
            stop = min(start + size, len(ids))
            x = iq(clean[start:stop])
            if scene == "clean":
                y = x
            else:
                if side == "lora":
                    x = x / x.abs().square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
                y = iq(np.stack([render(i, scene)[0] for i in range(start, stop)]))
            fixed = models["tcn_real_gain"].forward_controls(y, side)
            values = (y, fixed["coarse"], fixed["fixed_gain"], *(m(y, side) for m in models.values()))
            for wave in values:
                if wave.shape != y.shape or not bool(torch.isfinite(wave).all()):
                    raise ValueError("Predictor returned invalid native IQ")
            decisions.append(np.stack([classify(reader, wave, side) for wave in values]))
            estimates = torch.stack(values)
            phases = (x.conj() * estimates).mean(-1, keepdim=True)
            phases = phases / phases.abs().clamp_min(1e-8)
            err = (estimates - phases * x).abs().square().mean(-1)
            wave_errors.append((err / x.abs().square().mean(-1).clamp_min(1e-8)).cpu().numpy())
            dose = (estimates - y).abs().square().mean(-1).sqrt()
            edits.append((dose / y.abs().square().mean(-1).sqrt().clamp_min(1e-8)).cpu().numpy())
        decisions = np.concatenate(decisions, axis=1)
        if scene in controls and not np.array_equal(decisions[0], controls[scene][0]):
            raise ValueError(f"Replayed {side}/{scene} raw decisions differ from the historical control")
        rows.append(decisions)
        errors.append(np.concatenate(wave_errors, axis=1))
        effects.append(np.concatenate(edits, axis=1))
        print("SOURCE_VIEW_FROZEN", side, scene, len(ids), flush=True)
    strong = np.stack([controls[view][1] if view in controls else np.full(len(ids), -1) for view in VIEWS])
    with (root / side / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=rows, nmse=errors,
                 edit_rms=effects, strong=strong)


def score_ready(rt, side):
    project, root = Path(rt["project"]), Path(rt["run_root"])
    with np.load(root / side / "predictions.npz", allow_pickle=False) as data:
        values = {key: data[key] for key in ("ids", "rx", "day", "decisions", "nmse", "edit_rms", "strong")}
    for key, expected in zip(("ids", "rx", "day"), panel(project, side), strict=True):
        if not np.array_equal(values[key], expected):
            raise ValueError("Prediction order does not match the registered source physical IDs")
    shape = (len(VIEWS), len(MODES), PANEL_SIZE)
    for key in ("decisions", "nmse", "edit_rms"):
        if values[key].shape != shape or not np.isfinite(values[key]).all() or values[key].min() < 0:
            raise ValueError("Incomplete or invalid frozen source prediction matrix")
    strong = values["strong"]
    expected = tuple(view in replay.protocol.original.VIEWS for view in VIEWS)
    if strong.shape != (len(VIEWS), PANEL_SIZE) or tuple((strong >= 0).all(1)) != expected:
        raise ValueError("Frozen historical controls do not cover exactly their registered scenes")
    return values


def paired(candidate, reference, draws):
    delta = (candidate.astype(np.int8) - reference).reshape(-1, candidate.shape[-1])
    return dict(net=int(delta.sum()), fixed=int((delta > 0).sum()), harmed=int((delta < 0).sum()),
                ci95_pp=np.quantile(100 * delta.mean(0)[draws].mean(-1), [.025, .975]).tolist())


def score(rt):
    from .unified_inherited_v_truth import CLASSES_PER_SIDE, source_truth

    root, project = Path(rt["run_root"]), Path(rt["project"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Independent CPU scoring requires both frozen source prediction matrices")
    matrices = {side: score_ready(rt, side) for side in SIDES}
    for side, values in matrices.items():
        if values["decisions"].max() >= CLASSES_PER_SIDE[side] or values["strong"].max() >= CLASSES_PER_SIDE[side]:
            raise ValueError("Prediction class falls outside the original frozen reader")
    rng = np.random.default_rng(SEED + 2)
    results = {}
    for side, v in matrices.items():
        truth = source_truth(project, side, v["ids"], v["rx"])
        rx, day = v["rx"], v["day"]
        hit, strong = v["decisions"] == truth, v["strong"] == truth
        rx_keys = np.unique(rx)
        strata = [np.flatnonzero(rx == key) for key in rx_keys]
        draws = np.concatenate([rng.choice(g, (2000, len(g))) for g in strata], axis=1)
        by_view = {}
        for idx, view in enumerate(VIEWS):
            table = {}
            for arm, name in enumerate(MODES):
                prediction, correct = v["decisions"][idx, arm], hit[idx, arm]
                classes = np.unique(truth)
                f1 = [2 * np.sum((prediction == label) & (truth == label)) /
                      (np.sum(prediction == label) + np.sum(truth == label)) for label in classes]
                table[name] = dict(correct=int(correct.sum()), macro_f1=float(np.mean(f1)),
                                   vs_raw=paired(correct, hit[idx, 0], draws),
                                   vs_fir=paired(correct, hit[idx, MODES.index("fir_unroll")], draws),
                                   vs_fixed=paired(correct, hit[idx, MODES.index("fixed_real_dose")], draws),
                                   nmse_median=float(np.median(v["nmse"][idx, arm])),
                                   edit_rms_median=float(np.median(v["edit_rms"][idx, arm])),
                                   rx={str(k): int(correct[rx == k].sum()) for k in rx_keys},
                                   tx={str(k): int(correct[truth == k].sum()) for k in classes},
                                   day={str(k): int(correct[day == k].sum()) for k in np.unique(day)})
                if v["strong"][idx, 0] >= 0:
                    table[name]["vs_strong"] = paired(correct, strong[idx], draws)
            by_view[view] = table
        comps = {}
        for arm, name in enumerate(MODES):
            comps[name] = dict(six_correct=int(hit[1:, arm].sum()),
                               six_vs_raw=paired(hit[1:, arm], hit[1:, 0], draws),
                               six_vs_fir=paired(hit[1:, arm], hit[1:, MODES.index("fir_unroll")], draws),
                               six_vs_fixed=paired(hit[1:, arm], hit[1:, MODES.index("fixed_real_dose")], draws))
        results[side] = dict(packets=len(truth), by_view=by_view, summary=comps, strong_source=STRONG_SOURCE[side],
                             strong_correct={view: int(strong[i].sum()) for i, view in enumerate(VIEWS)
                                             if v["strong"][i, 0] >= 0})
    write(root / "scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0, results=results))
    print("INDEPENDENT_SOURCE_SCORE_COMPLETE", len(SIDES), len(VIEWS), len(MODES), flush=True)


def dispatch(runtime, rt):
    root = Path(rt["run_root"])
    root.mkdir()
    for side in SIDES:
        (root / side).mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))

    def child(stage, side=None, method=None):
        gpu = "" if side is None else str(rt["gpus"][side])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        folder = root if side is None else root / side
        name = stage if method is None else f"{stage}-{method}"
        argv = [rt["python"], "-u", "-m", MODULE, stage, str(runtime)]
        argv.extend(arg for arg in (side, method) if arg is not None)
        with (folder / f"{name}.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
            print("WORKER", stage, side, method, process.pid, gpu, flush=True)
            if process.wait():
                raise RuntimeError(f"{stage}/{side}/{method} failed")

    def side_worker(side):
        child("smoke", side)
        for method in METHODS:
            child("fit", side, method)
        child("predict", side)

    try:
        with ThreadPoolExecutor(max_workers=len(SIDES)) as pool:
            for result in [pool.submit(side_worker, side) for side in SIDES]:
                result.result()
        for side in SIDES:
            score_ready(rt, side)
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
        child("score")
        atomic(root / "state.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0))
    except (OSError, RuntimeError, ValueError, AssertionError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    base = read(context)
    rt = {key: base[key] for key in ("project", "python", "frozen_sources")}
    project = PurePosixPath(rt["project"])
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), gpus={"lora": 7, "wisig": 2},
              run_root=str(project / "runs" / RUN), release_root=str(project / "releases" / f"{RUN}-release"),
              external_releases=[
                  str(project / "runs" / item) for item in
                  (REFERENCE, POOL, replay.protocol.FIT_REF, replay.protocol.READOUT_REF)
              ] + [
                  str(project / "releases" / replay.WISIG_GENERATOR),
                  str(project / "releases" / "20261125-phase1-wisig-native-fir-source-m4-r01-release"),
              ])
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("dispatch", "smoke", "fit", "predict", "score", "publish"):
        stage = subs.add_parser(action)
        if action == "publish":
            for option in ("repo", "output", "context", "ssh-config"):
                stage.add_argument("--" + option, type=Path, required=True)
            continue
        stage.add_argument("runtime", type=Path)
        if action in ("smoke", "fit", "predict"):
            stage.add_argument("side", choices=SIDES)
        if action == "fit":
            stage.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    if args.action == "publish":
        return publish(args.repo, args.output, args.context, args.ssh_config)
    rt = read(args.runtime)
    check_runtime(rt)
    if args.action == "dispatch":
        dispatch(args.runtime, rt)
    elif args.action == "score":
        score(rt)
    elif args.action == "fit":
        fit(rt, args.side, args.method)
    else:
        {"smoke": smoke, "predict": predict}[args.action](rt, args.side)


if __name__ == "__main__":
    main()
