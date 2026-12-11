"""Source V frozen-head comparison of evidence-selected peer directions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import evidence_conditioned_study as io
from . import packet_dose_ladder as ladder
from .packet_iq_policy import BASELINES, pair_summary
from .peer_support_probe import DOSES, WIDTHS, donor, match_coefficients, verify
from .source_pair_consistency_study import NATIVE


PARENT = "20261211-phase1-expanded-bounded-shape-lora-wisig-m1-r01"
SEED = {"wisig": 2026122321, "lora": 2026122329}
CONTROLS = ("strong", "raw")
DIRECTIONS = ("near", "far", "verified_far", "real_gain")
ARTIFACT_MODES = CONTROLS + tuple(f"{arm}_{dose}" for dose in ("003", "012") for arm in DIRECTIONS)
PER_RECEIVER = 20


def cross_fold_directions(y, width, parity, check_index):
    y = y.unflatten(-1, (-1, width))
    check = slice(check_index, None, 4)
    sample = y[..., (check_index + 2) % 4::4]
    n = y.shape[1]
    position = torch.arange(n, device=y.device)
    gap = (position[None] - position[:, None]).abs()
    near, far = (gap >= 1) & (gap <= 2), gap >= 3
    common = near.any(-1) & far.any(-1)
    if not bool(common.any()):
        return None
    coefficient, score = match_coefficients(y, slice(parity, None, 2))
    validation = verify(y, check, coefficient)
    close, _ = donor(sample, score, coefficient, near)
    distant, _ = donor(sample, score, coefficient, far)
    verified, chosen = donor(sample, .5 * score + .5 * validation, coefficient, far)
    confidence = validation.gather(-1, chosen).squeeze(-1)
    radius = sample.abs().square().sum(-1).sqrt()
    verified_diff = verified - sample
    # A gain constant on this output fold preserves each affected sample's phase.
    gain = (sample.conj() * verified_diff).sum(-1).real.sign()
    candidates = torch.stack((close - sample, distant - sample, verified_diff, gain[..., None] * sample), 1)
    size = candidates.abs().square().sum(-1).sqrt()
    trusted = common & (confidence >= .85)
    active = trusted & (radius > 1e-7) & (size > 1e-7).all(1)
    patch = candidates * (active * radius)[:, None, :, None] / size.clamp_min(1e-7)[..., None]
    # Compare the same directions only where enough of the packet has independently verified donors.
    enough = trusted.sum(-1) * 10 >= common.sum()
    return patch.flatten(-2), active.repeat_interleave(width // 4, -1), enough


def readouts(y):
    batches, samples = y.shape
    directions = torch.zeros((batches, len(DIRECTIONS), samples), dtype=y.dtype, device=y.device)
    spans = torch.zeros((batches, 4), dtype=torch.int64, device=y.device)
    eligible = torch.zeros_like(y.real, dtype=torch.bool)
    for parity in (0, 1):
        for check in (1 - parity, 3 - parity):
            phase = (check + 2) % 4
            for width in WIDTHS:
                result = cross_fold_directions(y, width, parity, check)
                if result is None:
                    continue
                patch, active, usable = result
                spans[:, phase] = torch.where(usable, width, spans[:, phase])
                directions[:, :, phase::4] = torch.where(usable[:, None, None], patch, directions[:, :, phase::4])
                eligible[:, phase::4] = torch.where(usable[:, None], active, eligible[:, phase::4])
    waves = tuple(y[:, None] + dose * directions for dose in DOSES)
    expected = (eligible * y.abs().square()).sum(-1).sqrt()
    torch.testing.assert_close(directions.abs().square().sum(-1).sqrt(),
                               expected[:, None].expand(-1, len(DIRECTIONS)), atol=2e-5, rtol=2e-5)
    return waves, eligible, spans


def panel_selection(root, side, panel):
    ids, rx, day = ladder.selection(root, side, panel)
    selected = []
    for receiver in sorted(set(rx.tolist())):
        group = np.flatnonzero(rx == receiver)
        if len(group) < PER_RECEIVER:
            raise ValueError("Not enough preregistered physical packets per receiver")
        selected.extend(group[np.linspace(0, len(group) - 1, PER_RECEIVER, dtype=np.int64)].tolist())
    if len(selected) != 100:
        raise ValueError("Expected five source receiver groups")
    index = np.sort(np.asarray(selected, dtype=np.int64))
    return index, ids[index], rx[index], day[index]


@torch.no_grad()
def predict(project, side, root, panel, batch):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy

    numerical_policy()
    parent = project / "runs" / PARENT / side / f"panel{panel}"
    head = identity.reader(project, side)
    test = torch.randn(2, NATIVE[side][0], dtype=torch.complex64, device="cuda:0")
    waves, _, _ = readouts(test)
    shape = (2, identity.CLASSES_PER_SIDE[side])
    logits = head(waves[1][:, 2])
    if logits.shape != shape or not bool(logits.isfinite().all()):
        raise ValueError("Frozen head no-query smoke failed")
    print("PEER_SOURCE_REAL_CHECKPOINT_NO_QUERY_PASS", side, panel, flush=True)
    index, ids, rx, day = panel_selection(parent, side, panel)
    frozen = bench.load_npz(parent / "predictions.npz")
    if (str(frozen["side"]) != side or int(frozen["panel"]) != panel or int(frozen["seed"]) != SEED[side]
            or tuple(frozen["views"]) != bench.SCENES
            or any(not np.array_equal(frozen[name][index], value)
                   for name, value in (("ids", ids), ("rx", rx), ("day", day)))):
        raise ValueError("Frozen source controls do not match the preregistered panel")
    names = tuple(frozen["modes"])
    controls = frozen["predictions"][:, [names.index(k) for k in CONTROLS]][..., index]
    predictions, coverage, widths = [], [], []
    for scene in bench.SCENES:
        view = bench.load_npz(parent / f"{scene}.npz")
        if (str(view["side"]) != side or str(view["scene"]) != scene
                or any(not np.array_equal(view[name][index], value)
                       for name, value in (("ids", ids), ("rx", rx), ("day", day)))):
            raise ValueError("Wrong fixed source view")
        rows, spans, counts = [], [], []
        for start in range(0, len(index), batch):
            y = io.arr_tensor(view["raw"][index[start:start + batch]], "cuda:0")
            candidates, mask, scale = readouts(y)
            test = [head(wave) for group in candidates for wave in group.unbind(1)]
            if any(t.shape != (len(y), shape[1]) or not bool(t.isfinite().all()) for t in test):
                raise ValueError("Invalid frozen head output")
            rows.append(np.asarray(torch.stack([t.argmax(-1) for t in test]).tolist(), dtype=np.int16))
            counts.extend(mask.sum(-1).tolist())
            spans.extend(scale.tolist())
        predictions.append(np.concatenate(rows, -1))
        coverage.append(counts)
        widths.append(spans)
        print("PEER_SOURCE_PREDICTED", side, panel, scene, flush=True)
    bench.save_npz(root / f"panel{panel}.npz", side=side, panel=panel, ids=ids, rx=rx, day=day,
                   predictions=np.concatenate((controls, np.stack(predictions)), axis=1),
                   coverage=np.asarray(coverage), widths=np.asarray(widths),
                   views=bench.SCENES, modes=ARTIFACT_MODES)
    print("PEER_SOURCE_PREDICTIONS_FROZEN", side, panel, flush=True)


def score(project, side, root):
    rows = []
    for panel in (0, 1):
        parent = project / "runs" / PARENT / side / f"panel{panel}"
        _, ids, rx, day = panel_selection(parent, side, panel)
        frozen = bench.load_npz(root / f"panel{panel}.npz")
        p = frozen["predictions"]
        if (str(frozen["side"]) != side or int(frozen["panel"]) != panel
                or tuple(frozen["views"]) != bench.SCENES or tuple(frozen["modes"]) != ARTIFACT_MODES
                or p.shape != (7, len(ARTIFACT_MODES), len(ids))
                or not (0 <= p.min() <= p.max() < identity.CLASSES_PER_SIDE[side])
                or any(not np.array_equal(frozen[name], value)
                       for name, value in (("ids", ids), ("rx", rx), ("day", day)))):
            raise ValueError("Both complete same-side prediction panels must freeze before scoring")
        rows.append(frozen)
    if np.intersect1d(rows[0]["ids"], rows[1]["ids"]).size:
        raise ValueError("Source panels overlap")
    flags = [r["predictions"] == identity.source_truth(project, side, r["ids"], r["rx"])[None, None] for r in rows]

    def summarize(hits, receiver):
        results = {}
        support = np.ones_like(hits[1:, 0])
        for i, name in enumerate(ARTIFACT_MODES):
            correct = hits[:, i]
            result = dict(correct=correct.sum(-1).tolist(),
                          versus_primary=pair_summary(correct[1:], hits[1:, 0], support, receiver),
                          versus_raw=pair_summary(correct[1:], hits[1:, 1], support, receiver))
            if name.startswith("verified_far"):
                dose = name.rsplit("_", 1)[1]
                result["versus_gain"] = pair_summary(correct[1:], hits[1:, ARTIFACT_MODES.index(f"real_gain_{dose}")],
                                                      support, receiver)
                result["versus_near"] = pair_summary(correct[1:], hits[1:, ARTIFACT_MODES.index(f"near_{dose}")],
                                                      support, receiver)
            results[name] = result
        return results

    total = summarize(np.concatenate(flags, -1), np.concatenate([r["rx"] for r in rows]))
    per_panel = [summarize(hit, r["rx"]) for hit, r in zip(flags, rows, strict=True)]
    coverage = np.concatenate([r["coverage"] for r in rows], -1)
    widths = np.concatenate([r["widths"] for r in rows], 1)
    physical = dict(mean_coverage=(coverage.mean(-1) / NATIVE[side][0]).tolist(),
                    packets_edited=(coverage > 0).sum(-1).tolist(),
                    width_counts={str(w): (widths == w).sum((1, 2)).tolist() for w in (0, *WIDTHS)})
    bench.write_json(root / "scores.json", dict(side=side, baseline=BASELINES[side], scenes=bench.SCENES,
                                                combined=total, panels=per_panel, physical=physical))
    print("PEER_SOURCE_TRUTH_LAST_COMPLETE", side, flush=True)


def smoke():
    torch.manual_seed(42)
    for n, _ in NATIVE.values():
        y = torch.randn(2, 32, dtype=torch.complex64).repeat(1, n // 32)
        y = y + .04 * torch.randn_like(y)
        zero_test = y.clone()
        zero_test[:, 3::4] = 0
        normal_choice = cross_fold_directions(y, 32, 0, 1)[-1]
        zero_choice = cross_fold_directions(zero_test, 32, 0, 1)[-1]
        torch.testing.assert_close(normal_choice, zero_choice)
        waves, support, width = readouts(y)
        assert bool((width > 0).all()) and bool(support.any())
        for dose, restored in zip(DOSES, waves, strict=True):
            torch.testing.assert_close((restored - y[:, None]).abs().square().sum(-1).sqrt(),
                                       (support * y.abs().square()).sum(-1).sqrt()[:, None].expand(-1, 4) * dose,
                                       atol=2e-6, rtol=2e-5)
            assert torch.count_nonzero((restored - y[:, None]) * (~support[:, None])) == 0
            gain = (restored[:, 3] * y.conj())
            assert bool((gain.real[support] > 0.).all())
            torch.testing.assert_close(gain.imag, torch.zeros_like(gain.imag), atol=2e-6, rtol=0)
    print("PEER_SOURCE_SAME_SUPPORT_MATCHED_RMS_PASS", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "score", "smoke"))
    p.add_argument("project", nargs="?", type=Path)
    p.add_argument("side", nargs="?", choices=tuple(NATIVE))
    p.add_argument("root", nargs="?", type=Path)
    p.add_argument("--panel", type=int, choices=(0, 1), default=0)
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    if a.stage == "smoke":
        torch.set_num_threads(2)
        smoke()
    elif a.stage == "predict":
        predict(a.project, a.side, a.root, a.panel, a.batch)
    else:
        score(a.project, a.side, a.root)
