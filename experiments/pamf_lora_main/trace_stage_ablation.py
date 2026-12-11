"""Freeze source-only timing, phase and real-gain readouts of one trained restorer."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import evidence_conditioned_study as io
from . import packet_dose_ladder as ladder
from .factorized_iq_restore import power
from .packet_iq_policy import BASELINES, pair_summary
from .replay_guided_solver import advance
from .source_pair_consistency_study import NATIVE, load_candidates
from .trace_dose_iq_model import expand_window


PARENT = "20261211-phase1-simulator-supervised-normal-lora-wisig-m1-r02"
ARM = "trace_gain_cg"
SEEDS = {"wisig": 2026122321, "lora": 2026122329}
FIXED = ("strong", "raw")
NEW = ("measured", "clock", "clock_fill", "phase", "real_gain", "center",
       "phase_0012_matched", "gain_0012_matched", "final")
MODES = FIXED + NEW
BASELINE_MODES = {"measured": ARM + "_measured", "center": ARM + "_center", "final": ARM}
DOSES = (.003, .012)
FORCED_EDIT = tuple(f"{arm}_{dose:03d}_{sign}" for dose in (3, 12)
                    for arm in ("phase", "gain") for sign in ("same", "opposite"))
FORCED_NEW = ("measured", "clock_fill", "center", "final", *FORCED_EDIT)


def stage_readouts(state):
    write = state.raw.write
    advanced, filled = write.base.advanced, write.base.filled
    root = advanced + write.base.tail_dose * (filled - advanced)
    support = state.mask
    amp = root * (1. + support * expand_window(write.real_gain))
    phase = write.aligned
    dp, da = support * (phase - root), support * (amp - root)
    ps, ds = (power(v).clamp_min(0.).sqrt() for v in (dp, da))
    level = power(root * support).clamp_min(0.).sqrt()
    capacity = torch.minimum(torch.minimum(ps, ds), .012 * level)
    both = (ps > 1e-8) & (ds > 1e-8)
    capacity = torch.where(both, capacity, 0.)
    pm = dp * (capacity / ps.clamp_min(1e-8))
    am = da * (capacity / ds.clamp_min(1e-8))
    torch.testing.assert_close(power(pm), power(am), atol=2e-9, rtol=1e-5)
    return ((state.measured, advanced, root, phase, amp, write.center, root + pm, root + am, state.final),
            capacity / level.clamp_min(1e-8), state.delay_logit >= 0)


def fixed_direction_readouts(state):
    write = state.raw.write
    root = write.base.advanced + write.base.tail_dose * (write.base.filled - write.base.advanced)
    support = state.mask
    level = power(support * root).clamp_min(1e-16).sqrt()
    delayed = state.delay_logit >= 0
    main = state.raw.action.main
    step = (main[:, 1:] * main[:, :-1].conj()).angle()
    angle = advance(torch.nn.functional.pad(step.cumsum(-1), (1, 0)), delayed.to(step.dtype))
    energy = root.abs().square() * support
    packet_phase = (energy * angle).sum(-1, keepdim=True) / energy.sum(-1, keepdim=True).clamp_min(1e-12)
    phase = support * (packet_phase - angle)
    gain = support * expand_window(write.real_gain)
    amplitude = gain * root
    amp_rms = power(amplitude).sqrt()
    # On [0, pi/2] every sample's unit-phasor chord length is monotone.
    phase_interval = (torch.pi / 2) / phase.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    ceiling = power(root * (torch.polar(torch.ones_like(phase), phase_interval * phase) - 1.)).sqrt()
    safe_amp = amp_rms.clamp_min(1e-12)
    small_gain = DOSES[-1] * level / safe_amp * gain.abs().amax(-1, keepdim=True)
    valid = ((ceiling > DOSES[-1] * level) & (amp_rms > level * 1e-7)
             & (phase.abs().amax(-1, keepdim=True) > 1e-5) & (small_gain <= .35))
    waves = []
    for dose in DOSES:
        extent = torch.where(valid, dose * level, 0.)
        left = torch.zeros_like(level)
        right = torch.where(valid, phase_interval, 0.)
        for _ in range(21):
            start = (left + right) / 2.
            r = power(root * (torch.polar(torch.ones_like(phase), start * phase) - 1.)).sqrt()
            left, right = torch.where(r < extent, start, left), torch.where(r >= extent, start, right)
        angle = (left + right) / 2. * phase
        swings = tuple(root * torch.polar(torch.ones_like(angle), sign * angle) for sign in (1., -1.))
        change = amplitude * (extent / safe_amp)
        outputs = (*swings, root + change, root - change)
        for wave in outputs:
            torch.testing.assert_close(power(wave - root).sqrt(), extent, atol=2e-6, rtol=3e-4)
        waves.extend(outputs)
    return ((state.measured, root, write.center, state.final, *waves),
            torch.where(valid, DOSES[-1], 0.), delayed)

def frozen_source(project, side, panel):
    side_root = project / "runs" / PARENT / side
    path = side_root / f"panel{panel}"
    ids, rx, day = ladder.selection(path, side, panel)
    original = bench.load_npz(path / "predictions.npz")
    if (str(original["side"]) != side or int(original["panel"]) != panel or int(original["seed"]) != SEEDS[side]
            or tuple(original["views"]) != bench.SCENES
            or any(not np.array_equal(original[k], v) for k, v in (("ids", ids), ("rx", rx), ("day", day)))):
        raise ValueError("Frozen source panel does not match the same-side readout")
    return side_root, path, original, (ids, rx, day)


@torch.no_grad()
def predict(project, side, root, panel, batch, forced=False):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy

    numerical_policy()
    side_root, path, original, (ids, rx, day) = frozen_source(project, side, panel)
    model, = load_candidates(side_root / "models", side, SEEDS[side], (ARM,), full_coverage=True,
                             shared_geometry=True, expanded_source=True)
    head = identity.reader(project, side)
    test = torch.randn(2, NATIVE[side][0], device="cuda:0", dtype=torch.complex64)
    staging = fixed_direction_readouts if forced else stage_readouts
    new = FORCED_NEW if forced else NEW
    state = model(test, details=True)
    acts, _, _ = staging(state)
    final = acts[new.index("final")] * state.raw.scale
    torch.testing.assert_close(final, model(test))
    if not bool(head(final).isfinite().all()):
        raise ValueError("Frozen head no-query smoke failed")
    print("TRACE_STAGE_REAL_NO_QUERY_PASS", side, panel, flush=True)
    names = tuple(original["modes"])
    rows, widths, delays = [], [], []
    for scene_no, scene in enumerate(bench.SCENES):
        view = bench.load_npz(path / f"{scene}.npz")
        if (str(view["side"]) != side or str(view["scene"]) != scene
                or any(not np.array_equal(view[k], value) for k, value in (("ids", ids), ("rx", rx), ("day", day)))):
            raise ValueError("Wrong frozen receive view")
        guesses, matched, delay = [], [], []
        for i in range(0, len(ids), batch):
            y = io.arr_tensor(view["raw"][i:i + batch], "cuda:0")
            state = model(y, details=True)
            waves, level, slot = staging(state)
            logits = [head(v * state.raw.scale) for v in waves]
            if any(x.shape != (len(y), identity.CLASSES_PER_SIDE[side])
                   or not bool(torch.isfinite(x).all()) for x in logits):
                raise ValueError("Nonfinite frozen stage logits")
            guesses.append(np.asarray(torch.stack([x.argmax(-1) for x in logits]).tolist(), dtype=np.int16))
            matched.extend(level.flatten().tolist())
            delay.extend(slot.flatten().tolist())
        stored = np.concatenate(guesses, -1)
        old = original["predictions"][scene_no]
        for mode, before in BASELINE_MODES.items():
            if not np.array_equal(stored[new.index(mode)], old[names.index(before)]):
                raise ValueError(f"Frozen source prediction changed for {side}/{panel}/{scene}/{mode}")
        rows.append(np.concatenate((old[[names.index(k) for k in FIXED]], stored), 0))
        widths.append(matched)
        delays.append(delay)
        print("TRACE_STAGE_SOURCE_PREDICTED", side, panel, scene, flush=True)
    bench.save_npz(root / f"panel{panel}.npz", side=side, panel=panel, ids=ids, rx=rx, day=day,
                   modes=FIXED + new, views=bench.SCENES, predictions=np.stack(rows), matched=np.asarray(widths),
                   delayed=np.asarray(delays))
    print("TRACE_STAGE_PREDICTIONS_FROZEN", side, panel, flush=True)


def score(project, side, root, forced=False):
    modes = FIXED + FORCED_NEW if forced else MODES
    panels = []
    for panel in (0, 1):
        _, _, original, (ids, rx, day) = frozen_source(project, side, panel)
        row = bench.load_npz(root / f"panel{panel}.npz")
        preds = row["predictions"]
        fixed = original["predictions"][:, [tuple(original["modes"]).index(m) for m in FIXED]]
        if (str(row["side"]) != side or int(row["panel"]) != panel or tuple(row["views"]) != bench.SCENES
                or tuple(row["modes"]) != modes or preds.shape != (7, len(modes), len(ids))
                or not np.array_equal(preds[:, :2], fixed)
                or not (0 <= preds.min() <= preds.max() < identity.CLASSES_PER_SIDE[side])
                or row["matched"].shape != (7, len(ids))
                or row["delayed"].shape != (7, len(ids))
                or any(not np.array_equal(row[k], v) for k, v in (("ids", ids), ("rx", rx), ("day", day)))):
            raise ValueError("Both complete stage panels must freeze before truth-side scoring")
        panels.append(row)
    if np.intersect1d(panels[0]["ids"], panels[1]["ids"]).size:
        raise ValueError("The stage panels share physical packets")
    correctness = [r["predictions"] == identity.source_truth(project, side, r["ids"], r["rx"])[None, None]
                   for r in panels]

    def paired(hit, rx, doses):
        whole = np.ones_like(hit[1:, 0])
        limited = doses[1:] > 1e-8
        scores = {mode: dict(correct=hit[:, i].sum(-1).tolist(),
                             versus_primary=pair_summary(hit[1:, i], hit[1:, 0], whole, rx),
                             versus_raw=pair_summary(hit[1:, i], hit[1:, 1], whole, rx))
                  for i, mode in enumerate(modes)}
        terms = (("clock", "measured"), ("clock_fill", "clock"), ("phase", "clock_fill"),
                 ("real_gain", "clock_fill"), ("center", "clock_fill"), ("center", "phase"),
                 ("center", "real_gain"), ("final", "center"), ("phase_0012_matched", "gain_0012_matched"))
        if forced:
            terms = tuple((label, "clock_fill") for label in FORCED_EDIT)
            terms += tuple((f"phase_{level}_{sign}", f"gain_{level}_{sign}")
                           for level in ("003", "012") for sign in ("same", "opposite"))
        contrasts = {}
        for left, right in terms:
            a, b = (hit[1:, modes.index(m)] for m in (left, right))
            mask = limited if forced or left == "phase_0012_matched" else whole
            contrasts[f"{left}__{right}"] = pair_summary(a, b, mask, rx)
        return dict(scores=scores, contrasts=contrasts, matched_count=int(limited.sum()))

    per_panel = [paired(hit, r["rx"], r["matched"]) for hit, r in zip(correctness, panels, strict=True)]
    rx = np.concatenate([r["rx"] for r in panels])
    doses = np.concatenate([r["matched"] for r in panels], -1)
    result = paired(np.concatenate(correctness, -1), rx, doses)
    result["median_matched_rms"] = float(np.median(doses[1:][doses[1:] > 1e-8])) if result["matched_count"] else 0.
    bench.write_json(root / "scores.json", dict(side=side, baseline=BASELINES[side], scenes=bench.SCENES,
                                                combined=result, panels=per_panel))
    print("TRACE_STAGE_TRUTH_LAST_COMPLETE", side, flush=True)


def smoke():
    torch.set_num_threads(2)
    for side, (width, _) in NATIVE.items():
        from .source_pair_consistency_study import model_for

        model = model_for(ARM, side).eval()
        torch.nn.init.normal_(model.gain_head.output.weight, std=.03)
        torch.nn.init.normal_(model.gain_head.output.bias, std=.15)
        y = torch.randn(2, width, dtype=torch.complex64)
        with torch.no_grad():
            state = model(y, details=True)
            wave, dose, _ = stage_readouts(state)
            torch.testing.assert_close(wave[-1] * state.raw.scale, model(y))
            assert bool(dose.isfinite().all()) and bool((dose <= .012001).all())
            for term in wave[6:8]:
                assert torch.count_nonzero((term - wave[2]) * (1 - state.mask)) == 0
            forced, active, _ = fixed_direction_readouts(state)
            assert bool((active > 0).any())
            for term in forced[4:]:
                assert torch.count_nonzero((term - forced[1]) * (1 - state.mask)) == 0
            for term in (*forced[4:6], *forced[8:10]):
                torch.testing.assert_close(term.abs(), forced[1].abs(), atol=2e-6, rtol=2e-5)
            reduced = type(state.raw)(**vars(state.raw))
            write = reduced.write
            small = write.base._replace(advanced=write.base.advanced * .01, filled=write.base.filled * .01)
            reduced.write = write._replace(base=small, real_gain=torch.zeros_like(write.real_gain))
            idle, support, _ = fixed_direction_readouts(state._replace(raw=reduced))
            assert not bool(support.any())
            assert all(torch.equal(v, idle[1]) for v in idle[4:])
    print("TRACE_STAGE_SMOKE_PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score", "smoke"))
    parser.add_argument("project", nargs="?", type=Path)
    parser.add_argument("side", nargs="?", choices=tuple(NATIVE))
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--panel", type=int, choices=(0, 1), default=0)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--forced-doses", action="store_true")
    a = parser.parse_args()
    if a.stage == "smoke":
        smoke()
    elif a.stage == "predict":
        predict(a.project, a.side, a.root, a.panel, a.batch, a.forced_doses)
    else:
        score(a.project, a.side, a.root, a.forced_doses)
