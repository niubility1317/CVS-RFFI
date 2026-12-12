"""Explore post hoc ceilings of the fixed source-U waveform predictions from 2253 and 2263.

Analyze the shared disturbance panel jointly. Different redraws stay separate.
No access to waveforms, classifier weights, labels, or target data.
"""
import argparse
import json
from pathlib import Path

import torch


def subsets(fixed, actions, labels, side):
    native = fixed[:, 0 if side == "wisig" else 1]
    pawr = fixed[:, 2]
    known = native | pawr
    full = actions["full"]

    def any_of(*columns):
        return torch.stack([actions[key].any(1) for key in columns]).any(0)

    common = any_of("reference", "shared")
    # natural_g removes G, leaving the shared term with D, and vice versa.
    d = any_of("only_d", "natural_g")
    g = any_of("only_g", "natural_d")
    both = any_of("no_shared", "full")
    all_parts = common | d | g | both
    joint_needed = both & ~common & ~d & ~g
    winner = full.any(1)
    solo = full.sum(1) == 1
    novel = ~known
    breakdown = dict(common=int((novel & common).sum()),
                     d_single_only=int((novel & ~common & d & ~g).sum()),
                     g_single_only=int((novel & ~common & g & ~d).sum()),
                     either_single=int((novel & ~common & d & g).sum()),
                     joint_required=int((novel & joint_needed).sum()))
    if sum(breakdown.values()) != int((novel & all_parts).sum()):
        raise ValueError("The five subsets must partition new opportunities")
    return dict(n=len(fixed), native=int(native.sum()), pawr=int(pawr.sum()),
                single_best=int(full.sum(0).max()), any_full=int(winner.sum()),
                any_subset=int(all_parts.sum()), baselines_combined=int(known.sum()),
                extra_full=int((novel & winner).sum()), extra_subset=sum(breakdown.values()),
                extra_partition=breakdown, joint_required=int(joint_needed.sum()),
                full_joint_required=int((joint_needed & winner).sum()),
                every_full_improves=int((novel & full.all(1)).sum()),
                every_full_loses=int((pawr & native & ~winner).sum()),
                models={key: dict(count=int(col.sum()), new=int((novel & col).sum()),
                                  unique_new=int((novel & col & solo).sum()),
                                  lose_both=int((pawr & native & ~col).sum()))
                        for key, col in zip(labels, full.T, strict=True)})


def load(root, side):
    folder = root / side
    meta = json.loads((folder / "source-u.json").read_text(encoding="utf-8"))
    groups, methods = meta["hold"], meta["methods"]
    if groups != [450]*(6 if side == "wisig" else 2) or meta["side"] != side or len(methods) != 3:
        raise ValueError("Unexpected source-U panel")
    data, columns = [], None
    for i in range(len(groups)):
        obj = torch.load(folder / f"effects-{i}.pt", map_location="cpu", weights_only=True)
        if obj["group"] != i or obj["side"] != side or list(obj["methods"]) != methods:
            raise ValueError("Changed side, group or methods")
        if columns is not None and columns != obj["actions"]:
            raise ValueError("Changed intervention order")
        columns = obj["actions"]
        data.append([torch.stack([v[k] for v in obj["panels"][1:]]) for k in (0, 1, 2, 3, 4)])
    fixed, variants, *context = [torch.cat(xs, 1) for xs in zip(*data, strict=True)]
    if tuple(variants.shape) != (12, sum(groups), 3, 18) or variants.dtype != torch.bool:
        raise ValueError("Incomplete decisions")
    return fixed, dict(zip(columns, variants.unbind(-1), strict=True)), methods, context


def analyze(shape, sign, side):
    a, b = load(shape, side), load(sign, side)
    # Match the controls, selected endpoint, eligibility and support flags on every row.
    if (not torch.equal(a[0][:6], b[0][:6]) or not all(
            torch.equal(x[:6], y[:6]) for x, y in zip(a[3], b[3], strict=True))
            or a[1].keys() != b[1].keys()):
        raise ValueError("The common observations do not align")
    result = dict(side=side, runs=[shape.name, sign.name], panels={})
    for key, start, rows in (("archive", 0, [a, b]), ("shape_redraw", 6, [a]), ("sign_redraw", 6, [b])):
        fixed = rows[0][0][start:start+6].flatten(0, 1)
        labels = [name for row in rows for name in row[2]]
        actions = {k: torch.cat([r[1][k][start:start+6].flatten(0, 1) for r in rows], 1) for k in a[1]}
        if not (actions["reference"] == actions["reference"][:, :1]).all() or len(set(labels)) != len(labels):
            raise ValueError("Unmatched references or duplicate models")
        panel = subsets(fixed, actions, labels, side)
        panel["draws"] = []
        for j, fx in enumerate(fixed.chunk(3)):
            pieces = {k: x.chunk(3)[j] for k, x in actions.items()}
            panel["draws"].append(subsets(fx, pieces, labels, side))
        result["panels"][key] = panel
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("shape", type=Path)
    ap.add_argument("sign", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.shape, args.sign, args.side)))
