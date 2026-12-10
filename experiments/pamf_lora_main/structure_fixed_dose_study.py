"""Source-only matched nonzero dose tests for frozen projected CG directions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import evidence_conditioned_study as io
from . import packet_dose_ladder as ladder
from .factorized_iq_restore import power
from .packet_iq_policy import BASELINES, pair_summary
from .source_pair_consistency_study import load_candidates
from .structure_projected_iq_model import ARMS, expand_window, window_mean


DOSES = (.003, .006, .012)
DIRECTIONS = ("radial", "coherent", "cg")
MODES = ("strong", "raw", "center", *(f"{direction}_{dose:.3f}" for dose in DOSES for direction in DIRECTIONS))
SEEDS = {"wisig": 2026122021, "lora": 2026122029}
PARENT = "20261211-phase1-structure-projected-writeback-lora-wisig-m1-r01"


def matched_directions(state):
    w = state.raw.write
    directions = torch.stack((w.radial, w.proposal, state.mask * (state.inverse - w.advanced)))
    rms = window_mean(directions.abs().square()).clamp_min(1e-16).sqrt()
    center_rms = window_mean(w.center.abs().square()).clamp_min(1e-16).sqrt()
    use = (rms > 1e-6).all(0) & (center_rms > 1e-6)
    unit = directions / expand_window(rms)
    edits = unit * expand_window(use * center_rms)
    expected_energy = (center_rms.square() * use).expand_as(rms)
    torch.testing.assert_close(window_mean(edits.abs().square()), expected_energy, atol=2e-6, rtol=2e-4)
    radial_cosine = window_mean((unit[0].conj() * unit[1]).real)
    relative_cosine = (radial_cosine * use).sum(-1) / use.sum(-1).clamp_min(1)
    return edits, use.float().mean(-1), relative_cosine


def load_restorer(project, side):
    numerical_policy()
    folder = project / "runs" / PARENT / side / "models"
    model, = load_candidates(folder, side, SEEDS[side], (ARMS[1],), full_coverage=True, shared_geometry=True)
    return model, identity.reader(project, side)


@torch.no_grad()
def smoke(project, side):
    model, recognize = load_restorer(project, side)
    n = 256 if side == "wisig" else 8192
    probe = torch.randn(2, n, dtype=torch.complex64, device="cuda:0")
    state = model(probe, details=True)
    edits, _, _ = matched_directions(state)
    logits = recognize((state.raw.write.center + DOSES[0] * edits[1]) * state.raw.scale)
    if logits.shape != (len(probe), identity.CLASSES_PER_SIDE[side]) or not bool(logits.isfinite().all()):
        raise ValueError("Real-checkpoint no-query smoke failed")
    print("FIXED_DOSE_NO_QUERY_SMOKE_PASS", side, flush=True)


@torch.no_grad()
def predict(project, side, root, panel, batch):
    parent = project / "runs" / PARENT / side
    folder = parent / f"panel{panel}"
    ids, rx, day = ladder.selection(folder, side, panel)
    prior = bench.load_npz(folder / "predictions.npz")
    if (str(prior["side"]) != side or int(prior["panel"]) != panel or int(prior["seed"]) != SEEDS[side]
            or tuple(prior["views"]) != bench.SCENES
            or any(not np.array_equal(prior[k], v) for k, v in (("ids", ids), ("rx", rx), ("day", day)))):
        raise ValueError("Expected the matching frozen source prediction grid")
    center_index = tuple(prior["modes"]).index(f"{ARMS[1]}_center")
    model, recognize = load_restorer(project, side)
    waves, diagnostics = [], []
    for view, scene in enumerate(bench.SCENES):
        observed = bench.load_npz(folder / f"{scene}.npz")
        if (str(observed["side"]) != side or str(observed["scene"]) != scene
                or any(not np.array_equal(observed[k], v) for k, v in (("ids", ids), ("rx", rx), ("day", day)))):
            raise ValueError("Source IQ moved relative to the frozen packet IDs")
        predictions, coverage, cosine = [], [], []
        for start in range(0, len(ids), batch):
            y = io.arr_tensor(observed["raw"][start:start + batch], "cuda:0")
            state = model(y, details=True)
            center = state.raw.write.center
            edits, used, alignment = matched_directions(state)
            modified = [center, *(center + dose * d for dose in DOSES for d in edits)]
            logits = [recognize(z * state.raw.scale) for z in modified]
            if any(t.shape != (len(y), identity.CLASSES_PER_SIDE[side])
                   or not bool(t.isfinite().all()) for t in logits):
                raise ValueError("Nonfinite frozen source readout")
            predictions.append(torch.stack([v.argmax(-1) for v in logits]).cpu())
            coverage.append(used.cpu())
            cosine.append(alignment.cpu())
        predictions = np.asarray(torch.cat(predictions, -1).tolist(), dtype=np.int16)
        np.testing.assert_array_equal(predictions[0], prior["predictions"][view, center_index])
        waves.append(np.concatenate((prior["predictions"][view, :2], predictions)))
        diagnostics.append([torch.cat(coverage).tolist(), torch.cat(cosine).tolist()])
        print("FIXED_DOSE_VIEW", side, panel, scene, len(ids), flush=True)
    bench.save_npz(root / f"panel{panel}.npz", side=side, ids=ids, rx=rx, day=day, panel=panel,
                   views=bench.SCENES, modes=MODES, predictions=np.stack(waves), telemetry=np.asarray(diagnostics))
    print("FIXED_DOSE_FROZEN", side, panel, flush=True)


def score(project, side, root):
    panels = [bench.load_npz(root / f"panel{k}.npz") for k in (0, 1)]
    for k, p in enumerate(panels):
        ids, rx, day = ladder.selection(project / "runs" / PARENT / side / f"panel{k}", side, k)
        if (str(p["side"]) != side or int(p["panel"]) != k or tuple(p["views"]) != bench.SCENES
                or tuple(p["modes"]) != MODES or p["predictions"].shape != (7, len(MODES), len(ids))
                or not np.isfinite(p["telemetry"]).all()
                or p["predictions"].min() < 0 or p["predictions"].max() >= identity.CLASSES_PER_SIDE[side]
                or any(not np.array_equal(p[key], v) for key, v in (("ids", ids), ("rx", rx), ("day", day)))):
            raise ValueError("Both full prediction panels must be frozen before scoring")
    if np.intersect1d(panels[0]["ids"], panels[1]["ids"]).size:
        raise ValueError("Physical packets overlap across source panels")
    hits = [p["predictions"] == identity.source_truth(project, side, p["ids"], p["rx"])[None, None]
            for p in panels]
    complete = np.concatenate(hits, -1)
    rx = np.concatenate([p["rx"] for p in panels])
    telemetry = np.concatenate([p["telemetry"] for p in panels], -1)

    def paired(left, right):
        a, b = (complete[:, MODES.index(n)] for n in (left, right))
        return dict(pair_summary(a[1:], b[1:], np.ones_like(a[1:]), rx),
                    clean_net=int(a[0].sum() - b[0].sum()),
                    panel_net=[int(x.sum() - y.sum()) for x, y in zip(np.split(a[1:], 2, axis=-1),
                                                                     np.split(b[1:], 2, axis=-1))],
                    scene_net=(a.sum(-1) - b.sum(-1)).tolist())

    modes = dict(zip(MODES, complete.sum(-1).T.tolist(), strict=True))
    rows = {}
    for dose in DOSES:
        radial, coherent, cg = (f"{direction}_{dose:.3f}" for direction in DIRECTIONS)
        rows[f"{dose:.3f}"] = dict(radial_vs_center=paired(radial, "center"),
                                  coherent_vs_radial=paired(coherent, radial), cg_vs_radial=paired(cg, radial),
                                  radial_vs_baseline=paired(radial, "strong"),
                                  coherent_vs_baseline=paired(coherent, "strong"), cg_vs_baseline=paired(cg, "strong"))
    bench.write_json(root / "fixed_dose_scores.json", dict(side=side, baseline=BASELINES[side],
                     correct=modes, contrasts=rows, coverage=telemetry[1:, 0].mean(-1).tolist(),
                     direction_cosine=telemetry[1:, 1].mean(-1).tolist()))
    print("FIXED_DOSE_TRUTH_LAST_COMPLETE", side, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "predict", "score"))
    parser.add_argument("project", type=Path)
    parser.add_argument("side", choices=tuple(SEEDS))
    parser.add_argument("root", type=Path)
    parser.add_argument("--panel", type=int, choices=(0, 1))
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "predict":
        if args.panel is None:
            parser.error("Prediction needs a source panel")
        predict(args.project, args.side, args.root, args.panel, args.batch)
    elif args.stage == "score":
        score(args.project, args.side, args.root)
    else:
        smoke(args.project, args.side)
