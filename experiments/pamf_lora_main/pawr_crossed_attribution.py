"""Paired replays for the complete 4 by 4 fixed direction experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .pawr_frame_attribution import packet_difference, rescued


FRAMES = "20261213-phase1-pawr-carrier-frames-lora-wisig-s2026122363-r01"
FAMILIES = ("17", "25", "26", "27")
PAIRS = [f"D{x}_G{y}" for x in FAMILIES for y in FAMILIES]


def verify(rec, original):
    if (original["seed"] != 2026122363 or original["side"] != rec["side"]
            or tuple(original["names"]) != ("expanded", "stationary", "tracked", "remote")):
        raise ValueError("Incorrect earlier source")
    differences = {key: int((rec[key][:7] != original[key][:7]).sum())
                   for key in ("fixed", "choice", "active", "enabled")}
    cols = dict(zip(rec["names"], rec["hits"][:7].unbind(-1), strict=True))
    for j, label in enumerate(FAMILIES):
        keys = ["D17_G17_full" if j == 0 else "original"+label]
        keys.extend([tag+label for tag in ("solo_G", "solo_D", "endpoint_D", "endpoint_G")])
        for k, col in zip(keys, [0, 3, 4, 5, 6], strict=True):
            differences[k] = int((cols[k] != original["hits"][:7, :, j, col]).sum())
    if any(differences.values()):
        raise ValueError(f"Different source replay: {differences}")
    return differences


def panel(rec, rows, side, rng):
    table = dict(zip(rec["names"], rec["hits"][rows].unbind(-1), strict=True))
    fixed = rec["fixed"][rows]
    native = fixed[..., 0 if side == "wisig" else 1]
    pawr, ref = fixed[..., 2], fixed[..., 3]
    controls = dict(native=native, pawr=pawr, reference=ref, v17=table["D17_G17_full"])
    full = torch.stack([table[k+"_full"] for k in PAIRS], -1)
    diagonal = full[..., [0, 5, 10, 15]]
    originals = torch.stack([controls["v17"]]+[table["original"+k] for k in FAMILIES[1:]], -1)
    result = dict(rows=ref.numel(), controls={k: int(z.sum()) for k, z in controls.items()},
                  original_counts=originals.sum((0, 1)).tolist(),
                  diagonal_counts=diagonal.sum((0, 1)).tolist(), rows_by_pair={})
    result["cross_vs_equal"] = rescued(diagonal.any(-1), full.any(-1), native, pawr)
    result["cross_vs_original"] = rescued(originals.any(-1), full.any(-1), native, pawr)
    result["combined"] = int((originals.any(-1) | full.any(-1)).sum())
    for i, key in enumerate(PAIRS):
        a, b = key.split("_")
        ok = table[key+"_full"]
        row = dict(count=int(ok.sum()), new_both=int((ok & ~native & ~pawr).sum()),
                   harm_both=int((~ok & native & pawr).sum()),
                   unique=int(((full.int().sum(-1) == 1) & ok).sum()))
        for k, v in controls.items():
            row[k] = packet_difference(ok, v, rng)
        for arm, other, tag in (("D", b, "D17_"+b), ("G", a, a+"_G17")):
            comparisons = [table[key+"_drop"+arm], table["solo_"+other], table["endpoint_"+other]]
            y = torch.stack(comparisons, -1)
            kept = ok & ~y.any(-1)
            row[arm] = dict(novel=int((kept & ~native & ~pawr).sum()), gains=int(kept.sum()),
                            harms=int((~ok & y.all(-1)).sum()),
                            effects=[packet_difference(ok, z, rng) for z in comparisons],
                            change=packet_difference(ok, table[tag+"_full"], rng))
        # Complementary value of using both updates instead of V17 in one or both slots.
        left, right = table[a+"_G17_full"], table["D17_"+b+"_full"]
        old = controls["v17"]
        row["only_joint_upgrade"] = int((ok & ~left & ~right & ~old).sum())
        row["only_joint_loss"] = int((~ok & left & right & old).sum())
        row["interaction"] = int(ok.sum()+old.sum()-left.sum()-right.sum())
        row["gain_both_baselines_every_draw"] = all(min(row[k]["repeats"]) > 0 for k in ("native", "pawr"))
        row["positive_contributions"] = all(v["net"] > 0 for k in "DG" for v in row[k]["effects"])
        if i in (0, 5, 10, 15):
            row["rescale"] = packet_difference(ok, originals[..., i//5], rng)
        result["rows_by_pair"][key] = row
    return result


def analyze(root, side):
    folder = root/side
    rec = torch.load(folder/"interventions.pt", weights_only=True, map_location="cpu")
    old = torch.load(root.parent/FRAMES/side/"interventions.pt", weights_only=True, map_location="cpu")
    info = json.loads((folder/"source-u.json").read_text(encoding="utf8"))
    if (rec["side"] != side or info["side"] != side or rec["seed"] != 2026122383
            or rec["parent"] != FRAMES or rec["dose"] != .003 or info["train"] != 0
            or info["prior_draws"] != [18, 19, 20] or info["additional_draws"] != [30, 31, 32]
            or rec["hits"].shape != (13, 450, 67) or rec["hits"].dtype != torch.bool):
        raise ValueError("Different study or cohort")
    result = dict(run=root.name, side=side, differences=verify(rec, old), panels={})
    rng = np.random.default_rng(rec["seed"])
    for k, rows in (("prior", slice(1, 7)), ("redraw", slice(7, 13)), ("pooled", slice(1, 13))):
        item = panel(rec, rows, side, rng)
        result["panels"][k] = item
        if k == "pooled":
            continue
        for name, row in item["rows_by_pair"].items():
            saved = info["results"][k]["methods"][name]
            if saved["count"] != row["count"] or row["new_both"] != saved["both_missed"]:
                raise ValueError("Mismatch with recorded pair")
            for i, arm in enumerate("DG"):
                for j, label in enumerate(("natural", "matched", "whole")):
                    if row[arm]["effects"][j]["net"] != saved[label][i]["delta"]:
                        raise ValueError("Intervention mismatch")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("side", choices=("wisig", "lora"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(analyze(args.folder, args.side)))
