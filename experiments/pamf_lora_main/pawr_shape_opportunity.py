"""Explore post hoc ceilings of fixed source-U waveform predictions from 2253, 2263 and 2283.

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


def load(root, side, *, first_only=False):
    folder = root / side
    meta = json.loads((folder / "source-u.json").read_text(encoding="utf-8"))
    groups, methods = meta["hold"], meta["methods"]
    pilot = meta["seed"] == 2026122283 and meta["additional_draws"] == [12, 13, 14]
    if groups != [450]*(1 if pilot else 6 if side == "wisig" else 2) or meta["side"] != side or len(methods) != 3:
        raise ValueError("Unexpected source-U panel")
    if first_only:
        groups = groups[:1]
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


def analyze(shape, sign, side, reversal=None):
    a, b = (load(r, side, first_only=reversal is not None) for r in (shape, sign))
    runs = [shape, sign]
    panels = [("archive", 0, [a, b]), ("shape_redraw", 6, [a]), ("sign_redraw", 6, [b])]
    if reversal is not None:
        c = load(reversal, side)
        runs.append(reversal)
        panels += [("reversal_archive", 0, [c]), ("all_archive", 0, [a, b, c]), ("reversal_redraw", 6, [c])]
    # Match the controls, selected endpoint, eligibility and support flags on every row.
    for item in ([b, c] if reversal is not None else [b]):
        if (not torch.equal(a[0][:6], item[0][:6]) or not all(
                torch.equal(x[:6], y[:6]) for x, y in zip(a[3], item[3], strict=True))
                or a[1].keys() != item[1].keys()):
            raise ValueError("The common observations do not align")
    result = dict(side=side, runs=[r.name for r in runs], panels={})
    for key, start, rows in panels:
        fixed = rows[0][0][start:start+6].flatten(0, 1)
        labels = [name for row in rows for name in row[2]]
        actions = {k: torch.cat([r[1][k][start:start+6].flatten(0, 1) for r in rows], 1) for k in a[1]}
        if not (actions["reference"] == actions["reference"][:, :1]).all() or len(set(labels)) != len(labels):
            raise ValueError("Unmatched references or duplicate models")
        panel = subsets(fixed, actions, labels, side)
        if key == "all_archive":
            old, new = actions["full"][:, :6].any(1), actions["full"][:, 6:].any(1)
            native = fixed[:, 0 if side == "wisig" else 1]
            extra = new & ~old
            panel["added_by_last_three"] = dict(
                new=int(extra.sum()), missed=int((~new & old).sum()),
                new_beyond_both_baselines=int((extra & ~native & ~fixed[:, 2]).sum()),
                by_draw=[int(s.sum()) for s in extra.chunk(3)])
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
    ap.add_argument("--reversal", type=Path, help="Restrict all arms to group zero for the 2283 pilot")
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.shape, args.sign, args.side, args.reversal)))
