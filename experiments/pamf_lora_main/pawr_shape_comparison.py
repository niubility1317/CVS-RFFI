"""Offline analysis of shared-span separation and shape supervision on Phase1 U."""
import argparse
import csv
import json
from pathlib import Path

from . import pawr_base_comparison as base

ROOT, SIDES, PANELS, ARMS = base.ROOT, base.SIDES, base.PANELS, base.ARMS
RUN = "20261213-phase1-pawr-orthogonal-shape-lora-wisig-s2026122253-r01"
VERSIONS = ("common", "shape", "marginal")
FACTORS = (("phase", "no_phase"), ("base", "no_base"), ("public", "no_shared"), ("additions", "shared"))


def load(side, root=ROOT):
    data = json.loads((root/RUN/f"{side}-source-u.json").read_text(encoding="utf8"))
    n = 6 if side == "wisig" else 2
    if (data["side"] != side or data["train"] != 1800 or data["steps"] != 2400
            or data["hold"] != [450]*n or tuple(data["methods"]) != VERSIONS
            or data["primary"] != "marginal" or data["additional_draws"] != [6, 7, 8]
            or [p["group"] for p in data["panels"]] != list(range(n))):
        raise ValueError("Incorrect paired replay or waveform fit")
    return [p["results"] for p in data["panels"]]


def summary(groups, version):
    result = base.summary(groups, version, FACTORS)
    for view, entry in result.items():
        rows = [g[view]["methods"][version] for g in groups]
        entry["geometry"] = geom = {}
        entry["leakage"] = sum(v["leakage"] for v in rows)
        for name in ("iq", "shape"):
            geom[name] = {key: sum(v["geometry"][name][key] for v in rows)
                          for key in ("original", "reduction", "improved", "rescued", "damaged")}
        table = entry["variants"]
        joint, shared = table["full"]["count"], table["shared"]["count"]
        # The actual D and G terms retain their final coefficients in this 2x2 contrast.
        left, right = table["natural_g"]["count"], table["natural_d"]["count"]
        entry["interaction"] = joint-left-right+shared
        entry["allocation"] = [(left-shared+joint-right)/2, (right-shared+joint-left)/2]
        if sum(entry["allocation"]) != entry["additions"]["delta"]:
            raise ValueError("Incorrect allocation of the joint action")
    return result


def flatten(side, version, results):
    for row in base.flatten(side, version, results):
        stored = results[row["panel"]]
        full = row["output"] == "full"
        for k, _ in FACTORS:
            row[k+"_contribution"] = stored[k]["delta"] if full else None
        for k in ("exclusive", "exclusive_lost", "interaction", "both_ends_wrong", "both_ends_right"):
            row[k] = stored[k] if full else None
        for name, numbers in stored["geometry"].items():
            for key, val in numbers.items():
                row[f"{name}_{key}"] = val if full else None
        for i, k in enumerate(("total", "d", "g", "common")):
            row["dose_"+k] = stored["dose"][i]/stored["active"] if full and stored["active"] else None
        yield row


def compare(root=ROOT):
    groups = {s: load(s, root) for s in SIDES}
    for version in VERSIONS:
        out = {s: summary(g, version) for s, g in groups.items()}
        for panel in PANELS:
            print(version, panel, base.screen(out.values(), panel))
        for side, results in out.items():
            yield from flatten(side, version, results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    entries = list(compare(args.root))
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(entries[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(entries)
