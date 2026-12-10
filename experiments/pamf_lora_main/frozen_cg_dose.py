"""Dose-response analysis for a fixed, signed receive-solver direction."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import evidence_conditioned_study as io
from . import packet_dose_ladder as ladder
from .factorized_iq_restore import power, real_dot
from .packet_iq_policy import BASELINES, pair_summary
from .shape_preserving_cg import ARMS, rms
from .source_pair_consistency_study import NATIVE, load_candidates


PARENT = "20261211-phase1-phase-shape-cg-lora-wisig-m1-r01"
SEEDS = {"wisig": 2026122321, "lora": 2026122329}
CTRL = ("strong", "raw", "shape_coarse_cg_center", "shape_coarse_cg_cg_matched")
DOSES_BP = (30, 60, 120, 240, 480, 960)
SIGNED_DOSES = tuple((size, sign) for size in DOSES_BP for sign in (1, -1))
MODES = CTRL + tuple(f"cg_{size}bp_{'same' if sign > 0 else 'opposite'}" for size, sign in SIGNED_DOSES)


def cg_direction(state):
    w = state.raw.write
    support = state.mask
    the_coarse, the_cg = w.directions
    sign = w.estimates.mean(-1).sign()
    valid = ((power(the_coarse) > 1e-10) & (power(the_cg) > 1e-10)
             & (sign != 0).all(-1, keepdim=True))
    c = w.base.center
    return c, support, valid * sign[:, 1:] * the_cg / rms(the_cg)


def dose_readouts(state):
    center, support, direction = cg_direction(state)
    amplitude = rms(center * support)
    return center, support, tuple(center + amplitude * (size * sign / 10000) * direction
                                  for size, sign in SIGNED_DOSES)


def scale_free_error(y, ref, support):
    y, ref = y * support, ref * support
    gain = real_dot(y, ref).clamp_min(0.) / power(y).clamp_min(1e-9)
    return power(ref - gain * y) / power(ref).clamp_min(1e-9)


@torch.no_grad()
def readout(project, side, output, panel, batch):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy

    numerical_policy()
    base = project / "runs" / PARENT / side
    panel_root = base / f"panel{panel}"
    seed = SEEDS[side]
    arm = ARMS[2]
    model, = load_candidates(base / "models", side, seed, (arm,), full_coverage=True, shared_geometry=True)
    recognize = identity.reader(project, side)
    fake = torch.randn(2, NATIVE[side][0], device="cuda:0", dtype=torch.complex64)
    state = model(fake, details=True)
    c, support, waves = dose_readouts(state)
    logits = recognize(waves[1] * state.raw.scale)
    if logits.shape != (2, identity.CLASSES_PER_SIDE[side]) or not torch.isfinite(logits).all():
        raise ValueError("Same-side frozen checkpoint no-query check failed")
    if torch.count_nonzero((waves[0] - c) * (1 - support)):
        raise ValueError("A fixed-dose edit changed unsupported samples")
    print("CG_DOSE_REAL_CHECKPOINT_NO_QUERY_PASS", side, panel, flush=True)

    ids, rx, day = ladder.selection(panel_root, side, panel)
    frozen = bench.load_npz(panel_root / "predictions.npz")
    if (str(frozen["side"]) != side or int(frozen["panel"]) != panel or int(frozen["seed"]) != seed
            or tuple(frozen["views"]) != bench.SCENES
            or any(not np.array_equal(frozen[k], v) for k, v in (("ids", ids), ("rx", rx), ("day", day)))):
        raise ValueError("Earlier source predictions differ from the registered panel")
    names = tuple(frozen["modes"])
    fixed = frozen["predictions"][:, [names.index(name) for name in CTRL]]
    clean = bench.load_npz(panel_root / "clean.npz")["raw"]
    views, shape_views, size_views, delay_views = [], [], [], []
    for scene in bench.SCENES:
        data = bench.load_npz(panel_root / f"{scene}.npz")
        if (str(data["side"]) != side or str(data["scene"]) != scene
                or any(not np.array_equal(data[k], v) for k, v in (("ids", ids), ("rx", rx), ("day", day)))):
            raise ValueError("Unexpected wave count or packet order")
        scores, shape, sizes, delayed, zero_scores = [], [], [], [], []
        for start in range(0, len(ids), batch):
            sl = slice(start, start + batch)
            y = io.arr_tensor(data["raw"][sl], "cuda:0")
            ref = io.arr_tensor(clean[sl], "cuda:0")
            state = model(y, details=True)
            c, support, waves = dose_readouts(state)
            level = state.raw.scale
            logits = [recognize(w * level) for w in waves]
            zero_scores.extend(recognize(c * level).argmax(-1).tolist())
            if any(t.shape != (len(y), identity.CLASSES_PER_SIDE[side]) or not torch.isfinite(t).all() for t in logits):
                raise ValueError("Bad logits on a fixed-dose waveform")
            scores.append(np.asarray(torch.stack([x.argmax(-1) for x in logits]).tolist(), dtype=np.int16))
            shape.append(np.asarray(torch.cat([scale_free_error(w * level, ref, support) for w in (c, *waves)], -1).tolist(),
                                    dtype=np.float32))
            sizes.append(np.asarray(torch.cat([power(w - c).sqrt() / rms(c * support) for w in waves], -1).tolist(),
                                    dtype=np.float32))
            delayed.append(np.asarray((state.delay_logit >= 0).flatten().tolist(), dtype=bool))
        if not np.array_equal(zero_scores, fixed[len(views), 2]):
            raise ValueError("Frozen zero-dose center no longer reproduces the registered source prediction")
        views.append(np.concatenate(scores, axis=-1))
        shape_views.append(np.concatenate(shape))
        size_views.append(np.concatenate(sizes))
        delay_views.append(np.concatenate(delayed))
        print("CG_DOSE_SOURCE_PREDICTED", side, panel, scene, flush=True)
    bench.save_npz(output / f"panel{panel}.npz", side=side, seed=seed, panel=panel, views=bench.SCENES, modes=MODES,
                   ids=ids, rx=rx, day=day, predictions=np.concatenate((fixed, np.stack(views)), axis=1),
                   shape=np.stack(shape_views), edit_rms=np.stack(size_views), delay=np.stack(delay_views))
    print("CG_DOSE_FROZEN", side, panel, flush=True)


def score(project, side, output):
    parent = project / "runs" / PARENT / side
    rows = []
    for panel in (0, 1):
        ids, rx, day = ladder.selection(parent / f"panel{panel}", side, panel)
        saved = bench.load_npz(output / f"panel{panel}.npz")
        p = saved["predictions"]
        if (str(saved["side"]) != side or int(saved["seed"]) != SEEDS[side] or int(saved["panel"]) != panel
                or tuple(saved["views"]) != bench.SCENES or tuple(saved["modes"]) != MODES
                or p.shape != (7, len(MODES), len(ids)) or p.min() < 0 or p.max() >= identity.CLASSES_PER_SIDE[side]
                or saved["shape"].shape != (7, len(ids), 1 + len(SIGNED_DOSES))
                or saved["edit_rms"].shape != (7, len(ids), len(SIGNED_DOSES))
                or saved["delay"].shape != (7, len(ids))
                or not np.isfinite(saved["shape"]).all() or not np.isfinite(saved["edit_rms"]).all()
                or any(not np.array_equal(saved[k], v) for k, v in (("ids", ids), ("rx", rx), ("day", day)))):
            raise ValueError("Fixed-dose matrix has not fully frozen")
        rows.append(saved)
    if np.intersect1d(rows[0]["ids"], rows[1]["ids"]).size:
        raise ValueError("The independent source panels overlap")
    hits = [row["predictions"] == identity.source_truth(project, side, row["ids"], row["rx"])[None, None] for row in rows]

    def summarize(h, rx, delay):
        result = {}
        strong, center = h[:, 0], h[:, 2]
        mask = np.ones_like(center[1:])
        for k, name in enumerate(MODES):
            current = h[:, k]
            data = dict(correct=current.sum(-1).tolist(),
                        versus_strong=pair_summary(current[1:], strong[1:], mask, rx),
                        versus_center=pair_summary(current[1:], center[1:], mask, rx),
                        clean_net=int((current[0].astype(int) - center[0]).sum()))
            if k >= len(CTRL):
                data["shift_net"] = [int(((current[1:].astype(int) - center[1:]) * (delay[1:] == val)).sum())
                                     for val in (False, True)]
            result[name] = data
        return result

    panels = [summarize(hit, r["rx"], r["delay"]) for hit, r in zip(hits, rows, strict=True)]
    all_hits = np.concatenate(hits, axis=-1)
    shift = np.concatenate([r["delay"] for r in rows], axis=-1)
    combined = summarize(all_hits, np.concatenate([r["rx"] for r in rows]), shift)
    shape = np.concatenate([r["shape"] for r in rows], axis=1)
    edits = np.concatenate([r["edit_rms"] for r in rows], axis=1)
    physical = {}
    for offset, name in enumerate(MODES[len(CTRL):]):
        result = shape[1:, :, offset + 1] / np.maximum(shape[1:, :, 0], 1.e-9)
        physical[name] = dict(shape_ratio_median=float(np.median(result)),
                              shape_gain_count=int((result < 1. - 1.e-6).sum()),
                              rms_median=float(np.median(edits[1:, :, offset])))
    bench.write_json(output / "scores.json", dict(side=side, baseline=BASELINES[side], seed=SEEDS[side], scenes=bench.SCENES,
                                                   panels=panels, combined=combined, physical=physical))
    print("CG_DOSE_TRUTH_LAST_COMPLETE", side, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "score"))
    p.add_argument("project", type=Path)
    p.add_argument("side", choices=tuple(SEEDS))
    p.add_argument("output", type=Path)
    p.add_argument("--panel", type=int, choices=(0, 1), default=0)
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    if a.stage == "predict":
        readout(a.project, a.side, a.output, a.panel, a.batch)
    else:
        score(a.project, a.side, a.output)


if __name__ == "__main__":
    main()
