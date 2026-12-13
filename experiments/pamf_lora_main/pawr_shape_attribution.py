"""Reconstruct the three-term factorial at the executed coefficients, on fixed source-U flags."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


# Bit 0 is the shared component, bit 1 DURA, bit 2 real gain.
ACTIONS = ("reference", "shared", "only_d", "natural_g", "only_g", "natural_d", "no_shared", "full")
COMPONENTS = ("shared", "dura", "gain")


def attribution(wave):
    if wave.shape[-1] != 8 or not np.isin(wave, [0, 1]).all():
        raise ValueError("Expected all eight subset outcomes")
    values = wave.astype(np.int32)
    totals = values.sum((0, 1))
    base, shared, d, sd, g, sg, dg, full = np.moveaxis(values, -1, 0)
    result = dict(counts=dict(zip(ACTIONS, totals.tolist(), strict=True)), components={})
    # Sum marginal changes over all six orders of introducing the shared, DURA and gain terms.
    all_changes = np.zeros_like(base)
    for j, label in enumerate(COMPONENTS):
        bit = 1 << j
        other = [k for k in (1, 2, 4) if k != bit]
        changes = [values[..., k+bit]-values[..., k] for k in (0, *other, sum(other))]
        numerator = 2*changes[0] + changes[1] + changes[2] + 2*changes[3]
        all_changes += numerator
        packet = numerator.sum(0)
        result["components"][label] = dict(
            contexts=[int(w.sum()) for w in changes], credit_sixths=int(numerator.sum()),
            positive_packets=int((packet > 0).sum()), negative_packets=int((packet < 0).sum()),
            order_sensitive=int(((np.max(changes, axis=0)>0) & (np.min(changes, axis=0)<0)).sum()))
    if not np.array_equal(all_changes, 6*(full-base)):
        raise ValueError("Branch changes do not recover the measured total")
    # Patterns in the order C, C+D, C+G, C+D+G with the same common waveform.
    cells = (shared*8+sd*4+sg*2+full).ravel()
    hits = np.bincount(cells, minlength=16)
    result["shared_patterns"] = {f"{k:04b}": int(n) for k, n in enumerate(hits)}
    result["rescues_over_shared"] = int(((shared == 0) & (full == 1)).sum())
    result["losses_to_shared"] = int(((shared == 1) & (full == 0)).sum())
    result["interaction_without_shared"] = int((dg-d-g+base).sum())
    result["interaction_with_shared"] = int((full-sd-sg+shared).sum())
    result["joint_only"] = int(((full > 0) & (values[..., :7].max(-1) == 0)).sum())
    result["joint_harm"] = int(((full == 0) & (values[..., :7].min(-1) > 0)).sum())
    return result


def consistent_contributions(decisions, names):
    """Intersect signs on each observation instead of comparing only four aggregate deltas."""
    x = {k: decisions[..., names.index(k)].astype(bool) for k in names}
    main = x["full"]
    result = {}
    for branch, survivor in (("d", "g"), ("g", "d")):
        controls = np.stack([x[k+"_"+branch] for k in ("natural", "matched", "refit")]
                            + [x["endpoint_"+survivor]], -1)
        win = main & ~controls.any(-1)
        loss = ~main & controls.all(-1)
        result[branch] = dict(gain=int(win.sum()), loss=int(loss.sum()),
                              win_by_draw=win.reshape(3, 2, -1).sum((1, 2)).tolist(),
                              loss_by_draw=loss.reshape(3, 2, -1).sum((1, 2)).tolist())
    def upper(keys):
        available = np.stack([x[k] for k in keys], -1).any(-1)
        return dict(retained=int(available.sum()), extra=int((available & ~main).sum()))
    result["dose"] = upper(("full", "half", "equal_old"))
    result["subset"] = upper(ACTIONS)
    result["endpoints"] = upper(("full", "endpoint_d", "endpoint_g"))
    return result


def analyze(root, side):
    folder = root / side
    meta = json.loads((folder / "source-u.json").read_text(encoding="utf8"))
    versions = meta["methods"]
    pilot = meta["seed"] == 2026122283 and meta["additional_draws"] == [12, 13, 14]
    pilot |= meta["seed"] in (2026122293, 2026122303) and meta["additional_draws"] == [15, 16, 17]
    pilot |= meta["seed"] == 2026122323 and meta["additional_draws"] == [18, 19, 20]
    pilot |= meta["seed"] in (2026122333, 2026122343) and meta["additional_draws"] == [21, 22, 23]
    if meta["side"] != side or meta["hold"] != [450]*(1 if pilot else 6 if side == "wisig" else 2):
        raise ValueError("Different cohort")
    groups, names = [], None
    for i in range(len(meta["hold"])):
        group = torch.load(folder / f"effects-{i}.pt", map_location="cpu", weights_only=True)
        if group["group"] != i or group["side"] != side or list(group["methods"]) != versions:
            raise ValueError("Counterfactual alignment error")
        if names is not None and group["actions"] != names:
            raise ValueError("Changed removal columns")
        names = group["actions"]
        selected = torch.stack([parts[1] for parts in group["panels"][1:]])
        if selected.shape != (12, 450, len(versions), len(names)):
            raise ValueError("Incomplete paired decisions")
        groups.append(np.asarray(selected.tolist(), dtype=np.int32))
    complete = np.concatenate(groups, axis=1)
    choices = complete[..., [names.index(k) for k in ACTIONS]]
    out = dict(side=side, run=root.name, methods={})
    for j, key in enumerate(versions):
        results = {}
        for panel, s in (("archive", 0), ("redraw", 6)):
            block = choices[s:s+6, :, j]
            item = attribution(block)
            item["agreement"] = consistent_contributions(complete[s:s+6, :, j], names)
            for action, count in item["counts"].items():
                if count != sum(g["results"][panel]["methods"][key]["variants"][action]["count"]
                                for g in meta["panels"]):
                    raise ValueError("Different classifier flags")
            item["draws"] = [attribution(block[k:k+2]) for k in (0, 2, 4)]
            results[panel] = item
        out["methods"][key] = results
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.folder, args.side)))
