"""Train and evaluate factorized receive inversion using only same-side source IQ."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .factorized_iq_restore import (ARMS, FactorizedRestorer, ReceiveAction, carrier_frame,
                                    normalized_loss, power, spectrum, unframe)


PAIR_RUN = "20261206-phase1-expanded-source-lora-wisig-s2026120541-r60"
PRIOR_PANELS = "20261210-phase1-scratch-joint-recovery-lora-wisig-s2026121201-r01"
MODEL_SEED = 2026121281
SPLIT_SEED = 2026121282
PANEL_SEEDS = (2026121283, 2026121287)
NATIVE = {"wisig": (256, 24), "lora": (8192, 0)}
MODES = ("strong", "raw", *ARMS, *(f"{name}_measured" for name in ARMS))


def model_for(arm, side, frame):
    return FactorizedRestorer(arm, NATIVE[side][1], phase_frame=frame == "phase")


def bank(project, side):
    root = project / "runs" / PAIR_RUN
    state = json.loads((root / "state.json").read_text("utf-8"))
    if (state["status"], state["target_reads"]) != ("SOURCE_SCORED", 0):
        raise ValueError("Unexpected source pair provenance")
    with np.load(root / side / "expanded_selection.npz", allow_pickle=False) as rows:
        ids, rx, causal = (rows[k] for k in ("fit_ids", "fit_rx", "causal"))
    data = torch.load(str(root / side / "expanded_pairs.pt"), map_location="cpu", mmap=True, weights_only=True)
    n, delay = NATIVE[side]
    count = len(ids)
    shape = {"observed": (count, 2, n), "noise": (count, 2, n),
             "clean": (count, n), "signal": (count, n), "reference": (count, n), "causal": (count,)}
    if (len(np.unique(ids)) != count or len(np.unique(rx)) != 5
            or any(tuple(data[k].shape) != w for k, w in shape.items())
            or data["causal"].tolist() != causal.tolist()):
        raise ValueError("Source bank roster or original aperture mismatch")
    eligible = causal == bool(delay)
    rng = np.random.default_rng(SPLIT_SEED)
    held = np.concatenate([rng.choice(np.flatnonzero((rx == k) & eligible), 72, replace=False)
                           for k in np.unique(rx)])
    use = np.setdiff1d(np.flatnonzero(eligible), held, assume_unique=False)
    print("FACTORIZED_SOURCE_CONTRACT", side, n, delay, len(use), len(held), len(ids), flush=True)
    return data, torch.tensor(use.tolist(), dtype=torch.long), torch.tensor(held.tolist(), dtype=torch.long)


def batch_data(data, ix, draw, active, device):
    clean = data["clean"][ix]
    y = torch.where(active[:, None], data["observed"][ix, draw], clean)
    signal = torch.where(active[:, None], data["signal"][ix], clean)
    reference = torch.where(active[:, None], data["reference"][ix], clean)
    return (v.to(device) for v in (y, clean, reference, signal, active))


@torch.no_grad()
def validate(model, data, held, batch, device):
    model.eval()
    values = torch.zeros(3, device=device)
    for ix in held.split(batch):
        for view in range(3):
            draw = torch.full_like(ix, min(view, 1))
            active = torch.full((len(ix),), view != 2, dtype=torch.bool)
            loss = normalized_loss(model, *batch_data(data, ix, draw, active, device))
            values[view] += loss * len(ix)
    return (values / len(held)).tolist()


def fit(project, side, out, arm, seed, steps, batch, frame):
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda:0"
    data, use, held = bank(project, side)
    model = model_for(arm, side, frame).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0005)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00015)
    sampler = torch.Generator().manual_seed(seed + 311)
    best = float("inf")
    params = sum(p.numel() for p in model.parameters())
    print("FACTORIZED_RANDOM_INIT", side, arm, seed, params, flush=True)
    for step in range(1, steps + 1):
        model.train()
        index = use[torch.randint(len(use), (batch,), generator=sampler)]
        draw = torch.randint(2, (batch,), generator=sampler)
        active = torch.rand(batch, generator=sampler) > .27
        loss = normalized_loss(model, *batch_data(data, index, draw, active, device))
        if not bool(loss.isfinite()):
            raise FloatingPointError("Nonfinite end-to-end source training loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step % 100 == 0:
            print("FACTORIZED_STEP", side, arm, step, float(loss.detach()), float(grad), flush=True)
        if step in (1, steps) or step % 400 == 0:
            value = validate(model, data, held, batch, device)
            print("FACTORIZED_VALID", side, arm, step, value, flush=True)
            cost = .5 * (value[0] + value[1]) + .55 * value[2]
            if cost < best:
                best, selected, best_value = cost, step, value
                weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    with out.open("xb") as stream:
        torch.save(dict(side=side, arm=arm, seed=seed, step=selected, steps=steps, source=PAIR_RUN, frame=frame,
                        initialization="random_only", fit=len(use), held=len(held), params=params,
                        source_cost=best_value, state=weights), stream)
    print("FACTORIZED_FROZEN", side, arm, selected, flush=True)


def smoke(frame):
    torch.set_num_threads(2)
    for name, (length, _) in NATIVE.items():
        q = torch.randn(2, length, dtype=torch.complex64)
        x = torch.randn_like(q)
        h = torch.randn(2, 64, dtype=q.dtype) * .12
        a = ReceiveAction(h, q, x)
        torch.testing.assert_close((a.apply(q).conj() * x).sum().real,
                                   (q.conj() * a.adjoint(x)).sum().real, atol=.002, rtol=.0001)
        active = torch.tensor([True, False])
        if frame == "phase":
            rotation = carrier_frame(q)
            torch.testing.assert_close(unframe(spectrum(q, rotation), rotation), q, atol=2e-6, rtol=2e-6)
        for arm in ARMS:
            model = model_for(arm, name, frame)
            loss = normalized_loss(model, q, x, x, x, active)
            if not bool(loss.isfinite()):
                raise FloatingPointError("Invalid synthetic source smoke")
            loss.backward()
            if any(p.grad is None or not bool(p.grad.isfinite().all()) for p in model.parameters()):
                raise RuntimeError(f"Invalid full-network gradient for {name}/{arm}")
            details = model(q, details=True)
            torch.testing.assert_close(model(q), details.restored * details.scale)
    print("FACTORIZED_FULL_NET_GRADIENT_AND_REFLECTED_ADJOINT_PASS", torch.__version__, flush=True)


def prepare(project, side, out):
    from . import adaptive_iq_frontend_study as bench
    from . import packet_dose_ladder as ladder
    from . import packet_iq_policy as earlier
    from . import parallel_iq_study as previous
    from .scratch_joint_restore_study import ANCHOR, LADDER

    exclude = [previous.panel(project, side, k)[0] for k in previous.SEEDS]
    exclude.extend(earlier.panel(project, side, k)[0] for k in (0, 1))
    for run in (LADDER, ANCHOR, PRIOR_PANELS):
        exclude.extend(ladder.selection(project / "runs" / run / side / f"panel{k}", side, k)[0] for k in (0, 1))
    for k, seed in enumerate(PANEL_SEEDS):
        ids, rx, day = previous.old.panel(project, side, seed=seed, exclude=np.concatenate(exclude))
        if np.intersect1d(ids, np.concatenate(exclude)).size:
            raise ValueError("Previously exposed source panel overlap")
        exclude.append(ids)
        target = out / f"panel{k}"
        bench.save_npz(target / "source_selection.npz", side=side, panel=k, ids=ids, rx=rx, day=day)
        previous.old.prepare(project, side, target, selection=(ids, rx, day))
        print("FACTORIZED_PANEL_READY", side, k, len(ids), flush=True)


def load_candidates(folder, side, seed, frame):
    result = []
    for arm in ARMS:
        raw = torch.load(folder / arm / "final.pt", map_location="cpu", weights_only=True)
        if (raw["side"], raw["arm"], raw["seed"], raw["initialization"], raw["source"], raw.get("frame", "native")) != (
                side, arm, seed, "random_only", PAIR_RUN, frame):
            raise ValueError("Wrong frozen same-side random checkpoint")
        model = model_for(arm, side, frame).cuda().eval()
        model.load_state_dict(raw["state"], strict=True)
        result.append(model)
    return result


@torch.no_grad()
def predict(project, side, out, weights, batch, panel, seed, frame):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import evidence_conditioned_study as io
    from . import packet_dose_ladder as ladder
    from . import parallel_iq_direction as original

    strong = original.Fork(project, side)
    reader = identity.reader(project, side)
    models = load_candidates(weights, side, seed, frame)
    probe = torch.randn(2, NATIVE[side][0], device="cuda:0", dtype=torch.complex64)
    strong.smoke(probe)
    for model in models:
        logits = reader(model(probe))
        if logits.shape != (2, identity.CLASSES_PER_SIDE[side]) or not bool(logits.isfinite().all()):
            raise ValueError("Frozen recognizer and scratch checkpoint smoke failed")
    print("FACTORIZED_REAL_CHECKPOINT_NO_QUERY_PASS", side, panel, flush=True)
    ids, rx, day = ladder.selection(out, side, panel)
    ref = bench.load_npz(out / "clean.npz")["raw"]
    scores, wave = [], []
    for scene in bench.SCENES:
        x = bench.load_npz(out / f"{scene}.npz")
        if (str(x["side"]) != side or str(x["scene"]) != scene
                or any(not np.array_equal(x[key], v) for key, v in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))):
            raise ValueError("Source view changed registered packet order")
        rows, metrics = [], []
        for j in range(0, len(ids), batch):
            y = io.arr_tensor(x["raw"][j:j + batch], "cuda:0")
            clean = io.arr_tensor(ref[j:j + batch], "cuda:0")
            states = [model(y, details=True) for model in models]
            outputs = [strong(y)[2], y, *(s.restored * s.scale for s in states),
                       *(s.measured * s.scale for s in states)]
            logits = [reader(v) for v in outputs]
            if any(t.shape != (len(y), identity.CLASSES_PER_SIDE[side]) or not bool(t.isfinite().all()) for t in logits):
                raise ValueError("Nonfinite same-side frozen prediction")
            rows.append(np.asarray(torch.stack([t.argmax(1) for t in logits]).tolist(), dtype=np.int16))
            den = power(clean).clamp_min(1e-8)
            level = power(y).clamp_min(1e-8).sqrt()
            metrics.append(np.asarray(torch.stack([torch.stack((
                (power(v - clean) / den)[:, 0], (power(v - y).sqrt() / level)[:, 0]))
                for v in outputs]).tolist()))
        scores.append(np.concatenate(rows, -1))
        wave.append(np.concatenate(metrics, -1))
        print("FACTORIZED_PREDICTED", side, panel, scene, len(ids), flush=True)
    bench.save_npz(out / "predictions.npz", side=side, panel=panel, seed=seed, ids=ids, rx=rx, day=day,
                   views=bench.SCENES, modes=MODES, predictions=np.stack(scores), wave=np.stack(wave), frame=frame)
    print("FACTORIZED_PREDICTIONS_FROZEN", side, panel, flush=True)


def score(project, side, root, seed, frame):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import packet_dose_ladder as ladder
    from .packet_iq_policy import BASELINES, pair_summary

    data = []
    for k in (0, 1):
        folder = root / f"panel{k}"
        ids, rx, day = ladder.selection(folder, side, k)
        f = bench.load_npz(folder / "predictions.npz")
        p, w = f["predictions"], f["wave"]
        if (str(f["side"]) != side or int(f["seed"]) != seed or int(f["panel"]) != k
                or str(f.get("frame", "native")) != frame or tuple(f["views"]) != bench.SCENES or tuple(f["modes"]) != MODES
                or p.shape != (7, len(MODES), len(ids)) or p.min() < 0 or p.max() >= identity.CLASSES_PER_SIDE[side]
                or w.shape != (7, len(MODES), 2, len(ids)) or not np.isfinite(w).all()
                or any(not np.array_equal(f[key], v) for key, v in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))):
            raise ValueError("Prediction matrix not fully frozen")
        data.append((ids, rx, p, w))
    if np.intersect1d(data[0][0], data[1][0]).size:
        raise ValueError("Independent source panels overlap")
    hits = [p == identity.source_truth(project, side, ids, rx)[None, None] for ids, rx, p, _ in data]

    def summary(correct, wave, rx):
        baseline = correct[:, 0]
        return {mode: dict(practical=pair_summary(correct[1:, k], baseline[1:], np.ones_like(baseline[1:]), rx),
                           clean_net=int(correct[0, k].sum() - baseline[0].sum()),
                           correct=correct[:, k].sum(-1).tolist(),
                           scene_net=(correct[:, k].sum(-1) - baseline.sum(-1)).tolist(),
                           nmse=float(wave[1:, k, 0].mean()), edit_rms=float(wave[1:, k, 1].mean()))
                for k, mode in enumerate(MODES)}

    panels = [summary(z, row[3], row[1]) for z, row in zip(hits, data, strict=True)]
    combined = summary(np.concatenate(hits, -1), np.concatenate([row[3] for row in data], -1),
                       np.concatenate([row[1] for row in data]))
    qualify = {arm: bool(all(z[arm]["practical"]["net"] > 0 and z[arm]["clean_net"] >= 0 for z in panels)
                         and combined[arm]["practical"]["ci95_pp"][0] > 0) for arm in ARMS}
    bench.write_json(root / "factorized_scores.json", dict(side=side, baseline=BASELINES[side],
                     seed=seed, scenes=bench.SCENES, panels=panels, combined=combined, qualify=qualify, frame=frame))
    print("FACTORIZED_TRUTH_LAST_COMPLETE", side, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "prepare", "predict", "score", "smoke"))
    p.add_argument("side", choices=tuple(NATIVE))
    p.add_argument("project", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=MODEL_SEED)
    p.add_argument("--panel", type=int, choices=(0, 1))
    p.add_argument("--models", type=Path)
    p.add_argument("--frame", choices=("native", "phase"), default="native")
    a = p.parse_args()
    if a.stage == "fit":
        fit(a.project, a.side, a.root, a.arm, a.seed, a.steps, a.batch, a.frame)
    elif a.stage == "prepare":
        prepare(a.project, a.side, a.root)
    elif a.stage == "predict":
        predict(a.project, a.side, a.root, a.models, a.batch, a.panel, a.seed, a.frame)
    elif a.stage == "score":
        score(a.project, a.side, a.root, a.seed, a.frame)
    else:
        smoke(a.frame)


if __name__ == "__main__":
    main()
