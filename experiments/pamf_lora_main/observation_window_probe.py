"""Blind source-only audit of native window scale and remote matching.

No model, labels, teacher predictions, restoration, or outside-packet inputs.
The clean counterpart is opened by the score stage after predictions exist.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view


SEED = 2026121001
CONFIG = {
    "wisig": dict(length=256, scales=(16, 32, 64), centres=(56, 88, 120, 152, 184, 216),
                  clean_offset=24, core=16, groups=15, per_group=8),
    "lora": dict(length=8192, scales=(64, 128, 256, 512), centres=tuple(range(512, 8192, 1024)),
                 clean_offset=0, core=64, groups=5, per_group=24),
}
MODES = ("fixed_fit_only", "fixed_crosschecked", "adaptive_crosschecked")
TOP_K = 4


def modes_for(spec):
    return (*MODES, *(f"fixed_{width}" for width in spec["scales"] if width != spec["scales"][1]))


def load_bank(path, side):
    bank = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    spec = CONFIG[side]
    groups = np.asarray(bank["source_group_rows"])
    if (bank["left"].ndim != 2 or bank["left"].shape[1] != spec["length"]
            or bank["left"].shape[0] != len(groups) or len(np.unique(groups)) != spec["groups"]):
        raise ValueError("Source bundle differs from its registered single dataset")
    if len(set(bank["physical_u_rows"])) != len(groups):
        raise ValueError("Source bundle contains duplicate physical IDs")
    return bank, groups


def panel(groups, per_group):
    rng = np.random.default_rng(SEED)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(groups == group), per_group, replace=False)
                                   for group in np.unique(groups)]))


def correlation(refs, query):
    dot = np.einsum("ij,j->i", refs.conj(), query)
    norms = np.linalg.norm(refs, axis=1) * np.linalg.norm(query)
    return np.clip(np.abs(dot) / np.maximum(norms, 1e-7), 0.0, 1.0)


def part_masks(width):
    # Four nonoverlapping blocks with a guard between adjacent fit/validation blocks.
    block = width // 4
    fit = np.r_[0:block - 1, 2 * block:3 * block - 1]
    valid = np.r_[block:2 * block - 1, 3 * block:width - 1]
    return fit, valid


class ScaleMatcher:
    def __init__(self, wave, width, valid_start):
        self.width = width
        step = max(4, width // 4)
        self.start = np.arange(valid_start, len(wave) - width + 1, step)
        shape = sliding_window_view(wave, width)
        frames = shape[self.start]
        fit, valid = part_masks(width)
        self.windows = (frames[:, fit], frames[:, valid])
        self.query_parts = (fit, valid)

    def read(self, packet, centre):
        start = centre - self.width // 2
        query = packet[start:start + self.width]
        fit, valid = self.query_parts
        qfit, qvalid = query[fit], query[valid]
        fit_scores = correlation(self.windows[0], qfit)
        fit_scores[np.abs(self.start - start) < self.width] = -1.
        eligible = np.flatnonzero(fit_scores >= 0)
        if not len(eligible):
            raise ValueError("Insufficient same-packet nonoverlapping references")
        ranked = eligible[np.argsort(-fit_scores[eligible], kind="stable")[:TOP_K]]
        held_scores = correlation(self.windows[1][ranked], qvalid)
        trust = np.minimum(fit_scores[ranked], held_scores)
        kept = int(np.argmax(trust))
        return (
            (self.start[ranked[0]] + self.width // 2, self.width, float(fit_scores[ranked[0]])),
            (self.start[ranked[kept]] + self.width // 2, self.width, float(trust[kept])),
        )


def predict(path, side, output):
    bank, groups = load_bank(path, side)
    spec = CONFIG[side]
    idx = panel(groups, spec["per_group"])
    # Only the first received view enters the observer. It never accesses clean IQ.
    waves = bank["left"][idx.tolist()].numpy()
    modes = modes_for(spec)
    records = np.empty((len(idx), len(spec["centres"]), len(modes), 3), dtype=np.float64)
    for row, wave in enumerate(waves):
        rms = float(np.sqrt(np.mean(np.abs(wave)**2)))
        if not np.isfinite(rms) or rms <= 0:
            raise ValueError("Invalid received source waveform")
        wave = wave / rms
        matchers = [ScaleMatcher(wave, width, spec["clean_offset"]) for width in spec["scales"]]
        for i, centre in enumerate(spec["centres"]):
            fit, verified = zip(*(item.read(wave, centre) for item in matchers), strict=True)
            best = max(verified, key=lambda result: result[2])
            records[row, i] = (fit[1], verified[1], best, *(v for j, v in enumerate(verified) if j != 1))
    with Path(output).open("xb") as stream:
        np.savez(stream, indices=idx, group=groups[idx], centres=spec["centres"],
                 modes=modes, side=side, records=records)
    print(f"SOURCE_IQ_ONLY_PREDICTIONS_FROZEN {side} {len(idx)}")


def validate_predictions(saved, spec, side, groups):
    idx = panel(groups, spec["per_group"])
    record = saved["records"]
    modes = modes_for(spec)
    if (str(saved["side"]) != side or tuple(saved["modes"]) != modes
            or not np.array_equal(idx, saved["indices"])
            or not np.array_equal(groups[idx], saved["group"])
            or tuple(saved["centres"]) != spec["centres"]
            or record.shape != (len(idx), len(spec["centres"]), len(modes), 3)
            or not np.isfinite(record).all()):
        raise ValueError("Expected registered source predictions before structural scoring")
    centres, widths, confidence = record.transpose(3, 0, 1, 2)
    if (not np.isin(widths, spec["scales"]).all() or not np.equal(centres, np.round(centres)).all()
            or np.any(centres - widths / 2 < spec["clean_offset"]) or np.any(centres + widths / 2 > spec["length"])
            or np.any(np.abs(centres - np.asarray(spec["centres"])[None, :, None]) < widths)
            or np.any(confidence < 0.) or np.any(confidence > 1.)):
        raise ValueError("Invalid window extent, overlap, or confidence")
    return idx, record


def score(path, side, predictions, output):
    bank, groups = load_bank(path, side)
    spec = CONFIG[side]
    with np.load(predictions, allow_pickle=False) as saved:
        idx, record = validate_predictions(saved, spec, side, groups)
    clean = bank["clean"][idx.tolist()].numpy()
    truth = np.empty(record.shape[:-1])
    width = spec["core"]
    half = width // 2
    shift = spec["clean_offset"]
    for r, wave in enumerate(clean):
        for c, centre in enumerate(spec["centres"]):
            target = wave[centre - shift - half:centre - shift + half]
            starts = record[r, c, :, 0].astype(int) - shift - half
            refs = wave[starts[:, None] + np.arange(width)]
            truth[r, c] = correlation(refs, target)
    rng = np.random.default_rng(SEED + 1)
    strata = [np.flatnonzero(groups[idx] == group) for group in np.unique(groups)]
    draws = np.concatenate([rng.choice(group, (2000, len(group))) for group in strata], axis=1)
    results = {}
    for i, mode in enumerate(modes_for(spec)):
        values = truth[:, :, i]
        confidence = record[:, :, i, 2]
        valid = {}
        for threshold in (0.60, 0.75, 0.90):
            accepted = confidence >= threshold
            count = int(accepted.sum())
            valid[str(threshold)] = dict(coverage=float(accepted.mean()), windows=count,
                                         clean_corr_mean=float(values[accepted].mean()) if count else None,
                                         clean_corr_ge_09=float((values[accepted] >= .9).mean()) if count else None)
        delta = (values - truth[:, :, 0]).mean(1)
        results[mode] = dict(mean_clean_corr=float(values.mean()), median_clean_corr=float(np.median(values)),
                             same_content_rate=float((values >= .9).mean()),
                             paired_diff_vs_fit_only=float(delta.mean()),
                             paired_ci_vs_fit_only=np.quantile(delta[draws].mean(1), [.025, .975]).tolist(),
                             scales={str(w): int((record[:, :, i, 1] == w).sum()) for w in spec["scales"]},
                             threshold_curve=valid)
    result = dict(dataset=side, packets=len(idx), scopes="source-U measurement audit only",
                  fit_operations=0, receiver_iq_views_to_predictor=1, restore_calls=0,
                  source_tx_reads=0, target_reads=0, criteria="common clean core normalized complex correlation",
                  evaluation_core=width, nominal_receive_latency=shift, results=results)
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("side", choices=CONFIG)
    parser.add_argument("source", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "predict":
        predict(args.source, args.side, args.predictions)
    else:
        if args.output is None:
            parser.error("score requires --output")
        score(args.source, args.side, args.predictions, args.output)


if __name__ == "__main__":
    main()
