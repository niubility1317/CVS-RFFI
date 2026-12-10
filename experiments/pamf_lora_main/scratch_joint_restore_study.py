"""Source-only training, native frozen evaluation, and independent paired scoring."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .scratch_joint_restore import VARIANTS, Channel, ScratchRestorer, aligned_pair, paired_phase, shape_terms, training_loss, power


SOURCE = {
    "wisig": ("20261201-phase1-wisig-unified-source-coverage-s2026120369-r02", 256, 6480, 15, 25.),
    "lora": ("20261201-phase1-lora-unified-source-coverage-s2026120361-r02", 8192, 3840, 5, 1.),
}
LADDER = "20261210-phase1-marginal-dose-ladder-lora-wisig-s2026121131-r01"
ANCHOR = "20261210-phase1-amplitude-anchor-veto-confirm-lora-wisig-s2026121141-r01"
PANEL_SEEDS = (2026121203, 2026121207)
EVAL_MODES = ("strong", *VARIANTS)


RECIPES = ("native", "phase_power", "aligned_shape")


def construct(variant, side, recipe):
    if recipe == "aligned_shape":
        # Archived WiSig full replay retains the receiver filter delay; LoRa crops it.
        return ScratchRestorer(variant, width=48, sample_delay=24 if side == "wisig" else 0)
    return ScratchRestorer(variant)


def sample_rate(side):
    return np.log10(SOURCE[side][-1]).item()


def bank(project, side, device):
    run, length, count, domains, _ = SOURCE[side]
    source = project / "runs" / run / "legal-source-pairs.pt"
    source = torch.load(str(source), map_location="cpu", mmap=True, weights_only=True)
    ids = source["physical_u_rows"]
    groups = np.asarray(source["source_group_rows"])
    if (len(ids) != count or len(set(ids)) != count or len(groups) != count
            or len(np.unique(groups)) != domains):
        raise ValueError("Unexpected side-specific source U roster")
    views = [source[k] for k in ("clean", "left", "right")]
    if any(x.dtype != torch.complex64 or tuple(x.shape) != (count, length) for x in views):
        raise ValueError("Unexpected side-specific native IQ layout")
    randomizer = np.random.default_rng(2026121202)
    held = np.concatenate([randomizer.choice(np.flatnonzero(groups == g), 360 // domains, replace=False)
                           for g in np.unique(groups)])
    use = np.setdiff1d(np.arange(count), held, assume_unique=True)
    print("SCRATCH_SOURCE", side, length, len(use), len(held), flush=True)
    return (torch.stack(views).to(device), torch.tensor(use.tolist(), dtype=torch.long, device=device),
            torch.tensor(held.tolist(), dtype=torch.long, device=device))


@torch.no_grad()
def assess(model, data, held, batch, rate, recipe):
    model.eval()
    score = torch.zeros(3, device=data.device)
    for ix in held.split(batch):
        x = data[0, ix]
        norms = power(x).clamp_min(1e-8)
        for view in range(3):
            target = x
            if recipe != "aligned_shape":
                out = model(data[view, ix], rate)
            if recipe == "aligned_shape":
                out, y, _, scale, _, _, aligned, _ = model(data[view, ix], rate, details=True)
                target, coherence = aligned_pair(aligned, x / scale, model.sample_delay)
                score[view] += ((.15 + .85 * coherence.square()) * power(out - target) +
                                .45 * (out.abs() - target.abs()).square().mean(-1) +
                                .24 * shape_terms(out, target)).sum()
            elif recipe == "phase_power":
                target, coherence = paired_phase(data[view, ix], x)
                envelope = (power(out).clamp_min(1e-8).sqrt() - norms.sqrt()).square()
                score[view] += (((.15 + .85 * coherence.square()) * power(out - target) +
                                 .7 * envelope) / norms + .16 * shape_terms(out, target)).sum()
            else:
                score[view] += (power(out - x) / norms).sum()
    result = (score / len(held)).tolist()
    if not all(np.isfinite(result)):
        raise RuntimeError("Nonfinite source validation")
    return result


def fit(project, side, out, variant, seed, steps, batch, recipe):
    if out.exists():
        raise FileExistsError(out)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    device = "cuda:0"
    model = construct(variant, side, recipe).to(device)
    data, use, held = bank(project, side, device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00012)
    rate = sample_rate(side)
    best_cost = float("inf")
    state = None
    print("SCRATCH_RANDOM_INIT", side, variant, seed, sum(p.numel() for p in model.parameters()), flush=True)
    for step in range(1, steps + 1):
        model.train()
        ix = use[torch.randint(len(use), (batch,), device=device)]
        view = torch.randint(0, 3, (batch,), device=device)
        value = training_loss(model, data[view, ix], data[0, ix], view == 0, rate, recipe)
        if not bool(value.isfinite()):
            raise ValueError("Nonfinite training objective")
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step == 1 or step % 100 == 0:
            print("SCRATCH_FIT", side, variant, step, float(value), flush=True)
        if step == 1 or step % 400 == 0 or step == steps:
            costs = assess(model, data, held, batch, rate, recipe)
            cost = costs[0] + (costs[1] + costs[2]) / 2
            print("SCRATCH_VALIDATION", side, variant, step, costs, flush=True)
            if cost < best_cost:
                best_cost = cost
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                selected, selected_costs = step, costs
    with out.open("xb") as stream:
        torch.save(dict(side=side, variant=variant, seed=seed, budget=steps, step=selected,
                        source_validation=selected_costs, initialization="random_only", recipe=recipe, state=state), stream)
    print("SCRATCH_FROZEN", side, variant, selected, flush=True)


def smoke():
    torch.manual_seed(123)
    for side, (_, length, _, _, _) in SOURCE.items():
        x = torch.randn(3, length, dtype=torch.complex64)
        y = x + .15 * torch.randn_like(x)
        flag = torch.tensor([False, False, True])
        for variant in VARIANTS:
            for recipe in RECIPES:
                model = construct(variant, side, recipe)
                model.zero_grad(set_to_none=True)
                value = training_loss(model, y, x, flag, sample_rate(side), recipe)
                value.backward()
                for name, p in model.named_parameters():
                    if p.grad is None or not bool(p.grad.isfinite().all()) or not bool(p.grad.abs().max() > 0):
                        raise ValueError(f"No finite learning signal for {variant}/{recipe}/{name}")
            assert model(y, sample_rate(side)).shape == y.shape
        coef = torch.randn(3, 14, dtype=torch.complex64) * .2
        op = Channel(coef, length)
        left = (op.forward(x).conj() * y).sum()
        right = (x.conj() * op.adjoint(y)).sum()
        torch.testing.assert_close(left, right, rtol=2e-4, atol=2e-4)
    print("SCRATCH_FULL_GRADIENT_AND_ADJOINT_PASS", torch.__version__, flush=True)


def prepare(project, side, out):
    from . import adaptive_iq_frontend_study as bench
    from . import packet_dose_ladder as ladder
    from . import packet_iq_policy as earlier
    from . import parallel_iq_study as prev

    excluded = [prev.panel(project, side, profile)[0] for profile in prev.SEEDS]
    excluded.extend(earlier.panel(project, side, k)[0] for k in (0, 1))
    for r in (LADDER, ANCHOR):
        excluded.extend(ladder.selection(project / "runs" / r / side / f"panel{k}", side, k)[0] for k in (0, 1))
    for k, seed in enumerate(PANEL_SEEDS):
        ids, rx, day = prev.old.panel(project, side, seed=seed, exclude=np.concatenate(excluded))
        excluded.append(ids)
        target = out / f"panel{k}"
        bench.save_npz(target / "source_selection.npz", side=side, panel=k, ids=ids, rx=rx, day=day)
        prev.old.prepare(project, side, target, selection=(ids, rx, day))
        print("SCRATCH_PANEL_PREPARED", side, k, len(ids), flush=True)


def load_models(root, side, seed, recipe):
    out = []
    for variant in VARIANTS:
        model = construct(variant, side, recipe).cuda().eval()
        raw = torch.load(root / variant / "final.pt", weights_only=True, map_location="cpu")
        if (raw["side"], raw["variant"], raw["seed"], raw["initialization"], raw.get("recipe", "native")) != (
                side, variant, seed, "random_only", recipe):
            raise ValueError("Wrong scratch checkpoint")
        model.load_state_dict(raw["state"], strict=True)
        out.append(model)
    return out


@torch.no_grad()
def predict(project, side, out, weights, batch, panel, seed, recipe):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import evidence_conditioned_study as io
    from . import packet_dose_ladder as ladder
    from . import parallel_iq_direction as original

    ids, rx, day = ladder.selection(out, side, panel)
    strong = original.Fork(project, side)
    reader = identity.reader(project, side)
    candidates = load_models(weights, side, seed, recipe)
    width = SOURCE[side][1]
    probe = torch.randn(2, width, device="cuda:0", dtype=torch.complex64)
    strong.smoke(probe)
    test = reader(probe)
    if test.shape != (2, identity.CLASSES_PER_SIDE[side]) or not bool(test.isfinite().all()):
        raise ValueError("Wrong same-side frozen native recognizer")
    for candidate in candidates:
        if not bool(candidate(probe, sample_rate(side)).isfinite().all()):
            raise ValueError("Invalid genuine scratch checkpoint")
    print("SCRATCH_REAL_CHECKPOINT_NO_QUERY_PASS", side, panel, flush=True)

    ref = bench.load_npz(out / "clean.npz")["raw"]
    scores, wav = [], []
    for scene in bench.SCENES:
        x = bench.load_npz(out / f"{scene}.npz")
        if (str(x["side"]) != side or str(x["scene"]) != scene or
            any(not np.array_equal(x[k], v) for k, v in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))):
            raise ValueError("Source testing physical order changed")
        rows, wave = [], []
        for j in range(0, len(ids), batch):
            y = io.arr_tensor(x["raw"][j:j + batch], "cuda:0")
            clean = io.arr_tensor(ref[j:j + batch], "cuda:0")
            outputs = [strong(y)[2], *(m(y, sample_rate(side)) for m in candidates)]
            logits = [reader(p) for p in outputs]
            if any(a.shape != (len(y), identity.CLASSES_PER_SIDE[side]) or not bool(a.isfinite().all()) for a in logits):
                raise ValueError("Bad score inputs")
            rows.append(np.asarray(torch.stack([a.argmax(1) for a in logits]).tolist(), dtype=np.int16))
            den = power(clean).clamp_min(1e-8)
            metrics = [(power(a - clean) / den, power(a - y).sqrt() / power(y).clamp_min(1e-8).sqrt())
                       for a in outputs]
            wave.append(np.asarray(torch.stack([torch.stack(v) for v in metrics]).tolist()))
        scores.append(np.concatenate(rows, -1))
        wav.append(np.concatenate(wave, -1))
        print("SCRATCH_PREDICTED", side, panel, scene, len(ids), flush=True)

    bench.save_npz(out / "predictions.npz", side=side, panel=panel, seed=seed, ids=ids, rx=rx, day=day,
                   views=bench.SCENES, modes=EVAL_MODES, predictions=np.stack(scores), wave=np.stack(wav), recipe=recipe)
    print("SCRATCH_PREDICTIONS_FROZEN", side, panel, flush=True)


def score(project, side, root, seed, recipe):
    from . import adaptive_iq_frontend_study as bench
    from . import conditioned_iq_recovery_identity as identity
    from . import packet_dose_ladder as ladder
    from .packet_iq_policy import BASELINES, pair_summary

    data = []
    for k in (0, 1):
        path = root / f"panel{k}"
        ids, rx, day = ladder.selection(path, side, k)
        payload = bench.load_npz(path / "predictions.npz")
        p = payload["predictions"]
        w = payload["wave"]
        if (str(payload["side"]) != side or int(payload["panel"]) != k or int(payload["seed"]) != seed or
            str(payload.get("recipe", "native")) != recipe or tuple(payload["views"]) != bench.SCENES or tuple(payload["modes"]) != EVAL_MODES or
            p.shape != (7, len(EVAL_MODES), len(ids)) or p.min() < 0 or p.max() >= identity.CLASSES_PER_SIDE[side] or
            w.shape != (7, len(EVAL_MODES), 2, len(ids)) or not np.isfinite(w).all() or
            any(not np.array_equal(payload[a], b) for a, b in zip(("ids", "rx", "day"), (ids, rx, day), strict=True))):
            raise ValueError("Incomplete frozen prediction matrix")
        data.append((ids, rx, p, w))
    if np.intersect1d(data[0][0], data[1][0]).size:
        raise ValueError("Source confirmation panels overlap")
    truth = [identity.source_truth(project, side, ids, rx) for ids, rx, _, _ in data]
    hit = [p == label[None, None] for (_, _, p, _), label in zip(data, truth, strict=True)]

    def summarize(correct, wave, rx):
        baseline = correct[:, 0]
        return {mode: dict(practical=pair_summary(correct[1:, i], baseline[1:], np.ones_like(baseline[1:]), rx),
                           clean_net=int(correct[0, i].sum() - baseline[0].sum()),
                           correct=correct[:, i].sum(-1).tolist(),
                           nmse=float(wave[1:, i, 0].mean()), clean_nmse=float(wave[0, i, 0].mean()),
                           mean_edit_rms=float(wave[1:, i, 1].mean()))
                for i, mode in enumerate(EVAL_MODES)}

    res = [summarize(h, row[3], row[1]) for row, h in zip(data, hit, strict=True)]
    joint = summarize(np.concatenate(hit, -1), np.concatenate([d[3] for d in data], -1),
                      np.concatenate([d[1] for d in data]))
    qualify = {m: bool(all(r[m]["practical"]["net"] > 0 and r[m]["clean_net"] >= 0 for r in res)
                       and joint[m]["practical"]["ci95_pp"][0] > 0) for m in VARIANTS}
    bench.write_json(root / "scratch_scores.json", dict(side=side, seed=seed, baseline=BASELINES[side], recipe=recipe,
                     scenes=bench.SCENES, screens=res, combined=joint, qualify=qualify))
    print("SCRATCH_INDEPENDENT_TRUTH_LAST_COMPLETE", side, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "prepare", "predict", "score", "smoke"))
    parser.add_argument("side", choices=tuple(SOURCE))
    parser.add_argument("project", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=2026121201)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--panel", choices=(0, 1), type=int, default=0)
    parser.add_argument("--recipe", choices=RECIPES, default="native")
    args = parser.parse_args()
    if args.stage == "smoke":
        torch.set_num_threads(1)
        smoke()
    elif args.stage == "fit":
        fit(args.project, args.side, args.root, args.variant, args.seed, args.steps, args.batch, args.recipe)
    elif args.stage == "prepare":
        prepare(args.project, args.side, args.root)
    elif args.stage == "predict":
        predict(args.project, args.side, args.root, args.models, args.batch, args.panel, args.seed, args.recipe)
    else:
        score(args.project, args.side, args.root, args.seed, args.recipe)


if __name__ == "__main__":
    main()
