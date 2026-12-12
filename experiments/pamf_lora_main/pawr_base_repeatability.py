"""Cross-draw repeatability from already frozen 2243 correctness flags only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


SEED = 2026122243
REPLICATES = 20000
ORDER = ("time_conditional", "moment_independent")


def interval(values, rng, radius):
    """Resample physical records within each archived 450-packet group, jointly across draws."""
    n = values.shape[1]
    axis = np.arange(-radius, radius+1)
    draws = np.zeros(REPLICATES, dtype=np.int64)
    for row in values:
        freq = np.bincount(row + radius, minlength=2*radius+1)
        used = freq > 0
        draws += rng.multinomial(n, freq[used]/n, REPLICATES) @ axis[used]
    return [int(v) for v in np.quantile(draws, (.025, .975), method="nearest")]


def paired_change(delta, rng):
    # Consecutive six-view blocks are the archived and redrawn versions of the same records.
    # The secondary environment count also keeps suburban and urban changes apart.
    cells = delta.reshape(2, 3, 2, -1, 450).sum(1)
    old, new = cells.sum(1)
    def transition(before, after):
        codes = 3*(np.sign(before)+1) + np.sign(after)+1
        return np.bincount(codes.ravel(), minlength=9).reshape(3, 3).tolist()
    report = dict(packet_transition=transition(old, new), sector_transition=transition(*cells))
    for key, arr in (("archive", old), ("redraw", new), ("change", new-old)):
        report[key] = dict(delta=int(arr.sum()), interval=interval(arr, rng, 12 if key == "change" else 6))
    return report


def analyze(folder, side):
    loc = folder / side
    info = json.loads((loc / "source-u.json").read_text(encoding="utf8"))
    if (info["side"] != side or info["additional_draws"] != [3, 4, 5]
            or info["hold"] != [450]*(6 if side == "wisig" else 2)
            or info["operators"] != {"time_conditional": "conditional", "moment_independent": "independent"}):
        raise ValueError("Unexpected frozen cohort")
    base, actions = [], []
    columns = None
    for i in range(len(info["hold"])):
        bundle = torch.load(loc / f"effects-{i}.pt", weights_only=True, map_location="cpu")
        if bundle["group"] != i or bundle["side"] != side or len(bundle["panels"]) != 13:
            raise ValueError("Mismatched archived and redrawn inputs")
        if columns is not None and bundle["actions"] != columns:
            raise ValueError("Waveform order changed")
        columns = bundle["actions"]
        # The training host has a legacy Torch NumPy bridge. Copy these small Boolean tables.
        first, second = [np.asarray(torch.stack(c).tolist(), dtype=np.int32)
                         for c in list(zip(*bundle["panels"][1:], strict=True))[:2]]
        for j, model in enumerate(ORDER):
            for name, selection in (("archive", slice(6)), ("redraw", slice(6, 12))):
                target = info["panels"][i]["results"][name]["methods"][model]["variants"]
                expected = [target[k]["count"] for k in columns]
                if list(second[selection, :, j].sum((0, 1))) != expected:
                    raise ValueError("Counterfactual results do not reproduce the observed group")
        base.append(first)
        actions.append(second)
    fixed = np.concatenate(base, axis=1)
    wave = np.concatenate(actions, axis=1)
    rng = np.random.default_rng(SEED)
    data = dict(side=side, order=["loss", "tie", "gain"], bootstrap=REPLICATES, seed=SEED, methods={})
    for j, model in enumerate(ORDER):
        options = {k: wave[..., j, i] for i, k in enumerate(columns)}
        references = dict(native=fixed[..., 0 if side == "wisig" else 1], pawr=fixed[..., 2], center=fixed[..., 3])
        for label in ("natural_d", "natural_g", "matched_d", "matched_g", "refit_d", "refit_g",
                      "endpoint_g", "endpoint_d", "phase_only", "plus_base", "no_phase"):
            references[label] = options[label]
        data["methods"][model] = {label: paired_change(options["full"]-x, rng) for label, x in references.items()}
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    print(json.dumps(analyze(args.folder, args.side)))
