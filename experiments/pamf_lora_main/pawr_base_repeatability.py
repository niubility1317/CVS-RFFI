"""Cross-draw repeatability and feature diagnostics from frozen source flags."""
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
    gate_run = info["additional_draws"] == [9, 10, 11]
    reversal = info["additional_draws"] == [12, 13, 14]
    private = info["additional_draws"] == [18, 19, 20]
    followup = info["additional_draws"] == [21, 22, 23]
    packet = private or followup or info["additional_draws"] == [15, 16, 17]
    shape_run = gate_run or reversal or packet or info["additional_draws"] == [6, 7, 8]
    if followup:
        seed = info["seed"]
        methods = {2026122333: ("expanded", "individual", "protected", "paired"),
                   2026122343: ("expanded", "independent", "factorial", "guarded")}[seed]
    elif private:
        methods, seed = ("single", "expanded", "marginal"), 2026122323
    elif packet:
        seed = info["seed"]
        methods = {2026122293: ("tangent", "decorrelated", "local"),
                   2026122303: ("pooled", "section", "context")}[seed]
    elif reversal:
        methods, seed = ("sum", "assigned", "protected"), 2026122283
    elif gate_run:
        methods, seed = ("separate", "interaction", "robust"), 2026122263
    elif shape_run:
        methods, seed = ("common", "shape", "marginal"), 2026122253
    else:
        methods, seed = ORDER, SEED
    if shape_run and (tuple(info["methods"]) != methods or info["seed"] != seed):
        raise ValueError("Unexpected training arm or seed")
    if (info["side"] != side or (not shape_run and info["additional_draws"] != [3, 4, 5])
            or info["hold"] != [450]*(1 if reversal or packet else 6 if side == "wisig" else 2)
            or (not shape_run and info["operators"] != {"time_conditional": "conditional", "moment_independent": "independent"})):
        raise ValueError("Unexpected frozen cohort")
    base, actions, geometry = [], [], []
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
        if shape_run:
            if tuple(bundle["methods"]) != methods:
                raise ValueError("Wrong shape method order")
            geometry.append(np.asarray(torch.stack([v[8] for v in bundle["panels"][1:]]).tolist()))
        for j, model in enumerate(methods):
            for name, selection in (("archive", slice(6)), ("redraw", slice(6, 12))):
                target = info["panels"][i]["results"][name]["methods"][model]["variants"]
                expected = [target[k]["count"] for k in columns]
                if list(second[selection, :, j].sum((0, 1))) != expected:
                    raise ValueError("Counterfactual results do not reproduce the observed group")
        base.append(first)
        actions.append(second)
    fixed = np.concatenate(base, axis=1)
    wave = np.concatenate(actions, axis=1)
    rng = np.random.default_rng(seed)
    data = dict(side=side, order=["loss", "tie", "gain"], bootstrap=REPLICATES, seed=seed, methods={})
    for j, model in enumerate(methods):
        options = {k: wave[..., j, i] for i, k in enumerate(columns)}
        references = dict(native=fixed[..., 0 if side == "wisig" else 1], pawr=fixed[..., 2], center=fixed[..., 3])
        extra = ("shared", "no_shared", "no_base") if shape_run else ("phase_only", "plus_base")
        for label in ("natural_d", "natural_g", "matched_d", "matched_g", "refit_d", "refit_g",
                      "endpoint_g", "endpoint_d", "no_phase", *extra):
            references[label] = options[label]
        data["methods"][model] = {label: paired_change(options["full"]-x, rng) for label, x in references.items()}
    if shape_run:
        data["comparisons"] = {}
        geo = np.concatenate(geometry, axis=1)
        contrasts = [(j, k) for j in range(1, len(methods)) for k in range(j-1, -1, -1)]
        for j, k in contrasts:
            label = f"{methods[j]}_vs_{methods[k]}"
            main = wave[..., j, columns.index("full")]
            other = wave[..., k, columns.index("full")]
            change = main - other
            table = paired_change(change, rng)
            for name, rows in (("archive", slice(6)), ("redraw", slice(6, 12))):
                current = change[rows]
                table[name].update(gain=int((current > 0).sum()), harm=int((current < 0).sum()))
                for ix, feature in enumerate(("iq", "shape")):
                    # Each model uses the same reference. More reduction means less actual error.
                    delta = geo[rows, :, j, 2+ix] - geo[rows, :, k, 2+ix]
                    better = delta > 0
                    table[name][feature] = dict(lower=int(better.sum()), same=int((delta == 0).sum()),
                        gain=int((better & (current > 0)).sum()), harm=int((better & (current < 0)).sum()),
                        difference=float(delta.sum()), reference=float(geo[rows, :, j, ix].sum()))
                for family in ("natural", "matched", "refit"):
                    arm = [columns.index(family+"_"+branch) for branch in ("d", "g")]
                    delta = (wave[rows, :, j, :][..., arm] - wave[rows, :, k, :][..., arm])
                    # Joint output gain minus the gain still present after removing a component.
                    table[name][family] = (current[..., None]-delta).sum((0, 1)).tolist()
            data["comparisons"][label] = table
        data["oracle"] = {}
        for key, rows in (("archive", slice(6)), ("redraw", slice(6, 12))):
            arrays = wave[rows]
            full = arrays[..., columns.index("full")]
            shared = arrays[..., columns.index("shared")]
            data["oracle"][key] = dict(best_full=int(full.max(-1).sum()),
                best_shared=int(shared.max(-1).sum()),
                rescued_above_shared=int(((full.max(-1)>0) & (shared.max(-1)==0)).sum()),
                missed_shared=int(((full.max(-1)==0) & (shared.max(-1)>0)).sum()))
    if gate_run:
        # Only the old six views coincide with the preceding study. The later draws differ.
        reference = folder.parent / info["parent"] / side
        parent, controls = [], []
        for i in range(len(info["hold"])):
            stored = torch.load(reference / f"effects-{i}.pt", weights_only=True, map_location="cpu")
            if stored["side"] != side or stored["group"] != i or stored["methods"][-1] != "marginal":
                raise ValueError("Wrong V3 archive")
            if tuple(stored["actions"]) != tuple(columns):
                raise ValueError("Inconsistent action families")
            aux = stored["panels"][1:7]
            controls.append(np.asarray(torch.stack([t[0] for t in aux]).tolist(), dtype=np.int32))
            parent.append(np.asarray(torch.stack([t[1][:, -1] for t in aux]).tolist(), dtype=np.int32))
        if not np.array_equal(fixed[:6], np.concatenate(controls, axis=1)):
            raise ValueError("Control outcomes differ between the gate and the frozen parent")
        teacher = np.concatenate(parent, axis=1)
        data["archive_vs_v3"] = {}
        for j, name in enumerate(methods):
            contrasts = {}
            for i, key in enumerate(columns):
                delta = wave[:6, :, j, i]-teacher[..., i]
                contrasts[key] = dict(delta=int(delta.sum()), gain=int((delta>0).sum()),
                                      harm=int((delta<0).sum()),
                                      interval=interval(delta.sum(0).reshape(-1, 450), rng, 6))
            data["archive_vs_v3"][name] = contrasts
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    print(json.dumps(analyze(args.folder, args.side)))
