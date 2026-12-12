"""Read the frozen 2173-2213 source-U aggregates. This module never reads waveforms or checkpoints."""
import argparse
import csv
import json
from pathlib import Path


RUNS = {
    2173: "20261212-phase1-pawr-crossfit-fields-lora-wisig-s2026122173-r01",
    2183: "20261212-phase1-pawr-moment-inversion-lora-wisig-s2026122183-r01",
    2193: "20261212-phase1-pawr-phase-cycle-lora-wisig-s2026122193-r01",
    2203: "20261212-phase1-pawr-coupled-operators-lora-wisig-s2026122203-r01",
    2213: "20261212-phase1-pawr-role-contrast-lora-wisig-s2026122213-r01",
}
ROOT = Path(__file__).resolve().parents[2] / "automation_reports" / "CV-SincNet"
VIEWS = ("disturbed", "draw1", "draw2", "draw3", "suburban", "urban", "clean")
SIDES = ("wisig", "lora")
# Corresponding full endpoint controls for each waveform. Secondary rows have only measured interventions.
INTERVENTIONS = {
    (2173, "cross"): ("matched", "whole", "natural", "recompute"),
    (2173, "independent"): ("independent", "whole", None, None),
    (2183, "moments"): ("matched", "whole", "natural", None),
    (2183, "linear"): ("linear", None, None, None),
    (2183, "blend"): ("blend", "blend_whole", None, None),
    (2193, "cycle"): ("matched", "whole", "natural", None),
    (2193, "new_cross"): ("center_matched", "center_whole", "center_natural", "center_recompute"),
    (2203, "cooperate"): ("matched", "whole", "natural", "recompute"),
    (2203, "sum"): ("sum_matched", "whole", None, None),
    (2203, "phase"): ("phase_increment", "phase_whole", None, None),
    (2203, "direct"): ("direct", None, None, None),
    (2213, "contrast"): ("matched", "whole", "natural", "recompute"),
    (2213, "phase"): ("phase_matched", "phase_whole", None, None),
    (2213, "combined"): ("combined_matched", None, None, None),
}
FAMILIES = ("equal", "whole", "natural", "recompute")


def load(run, side, root=ROOT):
    data = json.loads((root / RUNS[run] / f"{side}-source-u.json").read_text(encoding="utf8"))
    panels = data["panels"]
    if data["side"] != side or [p["group"] for p in panels] != list(range(6 if side == "wisig" else 2)):
        raise ValueError("Incomplete or foreign source replay")
    return data["primary"], [p["results"] for p in panels]


def delta(row, key, reference):
    item = row["variants"][key]
    pair = item[reference]
    if item["count"] - row[reference] != pair["delta"] or pair["delta"] != pair["recover"] - pair["harm"]:
        raise ValueError(f"Broken paired contrast {key} / {reference}")
    return pair["delta"]


def marginal(row, key, field, arm):
    # Removing D leaves G (and vice versa). A different waveform can share the same single-arm control.
    if field is None:
        return None
    if field == "phase_increment":
        # The 2203 phase_d/g columns assign the legacy update to the reference arm.
        # phase_other keeps that update and drops only the reference's new estimate.
        # Reconstruct only for homogeneous reference roles in the disturbed panel.
        usage = row["center_usage"]
        if usage[arm] == row["rows"]:
            return row["variants"]["phase"]["count"] - row["variants"]["phase_other"]["count"]
        if usage[arm] == 0:
            return row["phase_matched"][arm]["delta"]
        raise ValueError("Mixed reference roles require the per-packet counterfactual")
    if field == "independent":
        survivor = "recompute_g" if arm == 0 else "recompute_d"
        return row["variants"][key]["count"] - row["variants"][survivor]["count"]
    if field == "whole":
        survivor = "endpoint_g" if arm == 0 else "endpoint_d"
        return row["variants"][key]["count"] - row["variants"][survivor]["count"]
    return row[field][arm]["delta"]


def baseline(panel):
    return tuple(tuple(panel[v][k] for k in ("physical", "rows", "native", "pawr", "guard", "previous"))
                 for v in VIEWS)


def reduce_panel(run, primary, panels, key, side):
    groups = [g["disturbed"] for g in panels]
    total = sum(g["rows"] for g in groups)
    record = dict(study=run, output=key, primary=int(primary == key), domain=side, observations=total,
                  retained=sum(g["variants"][key]["count"] for g in groups))
    for ref in ("native", "pawr", "guard"):
        record[ref] = sum(g[ref] for g in groups)
        for view in VIEWS:
            record[f"{ref}_{view}"] = sum(delta(g[view], key, ref) for g in panels)
        for names in (("draw1", "draw2", "draw3"), ("urban", "suburban")):
            if sum(record[f"{ref}_{v}"] for v in names) != record[f"{ref}_disturbed"]:
                raise ValueError("The repeated or environmental partition no longer adds up")
        for label in ("recover", "harm"):
            record[f"{ref}_{label}"] = sum(g["variants"][key][ref][label] for g in groups)
        record[f"{ref}_pp"] = round(100 * record[f"{ref}_disturbed"] / total, 6)
    record["group_deltas_native"] = " / ".join(str(delta(g, key, "native")) for g in groups)
    keys = INTERVENTIONS.get((run, key), (None,) * 4)
    for family, field in zip(FAMILIES, keys, strict=True):
        for index, branch in enumerate(("D", "G")):
            record[f"{family}_{branch}"] = (
                sum(marginal(g, key, field, index) for g in groups) if field else None
            )
    # Natural contribution minus equal-energy contribution cancels the joint output.
    # This difference is the effect of rescaling the remaining (other) arm at fixed reference.
    for survivor, removed in (("D", "G"), ("G", "D")):
        record[f"rescale_remaining_{survivor}"] = (
            record[f"natural_{removed}"] - record[f"equal_{removed}"] if keys[0] and keys[2] else None
        )
    for index, arm in enumerate(("D", "G")):
        axis_key = {(2203, "phase"): "phase_matched", (2203, "cooperate"): "axis"}.get((run, key))
        record[f"including_base_{arm}"] = (
            sum(g[axis_key][index]["delta"] for g in groups) if axis_key else None
        )
    return record


def compare(root=ROOT, runs=RUNS):
    records = []
    reference = {}
    for run in runs:
        outputs = None
        for side in SIDES:
            primary, panels = load(run, side, root)
            origin = [baseline(p) for p in panels]
            if origin != reference.setdefault(side, origin):
                raise ValueError(f"Changed controls in {run} on {side}")
            names = set(panels[0]["disturbed"]["variants"])
            if primary not in names or (outputs is not None and names != outputs):
                raise ValueError("Cross-domain intervention names differ")
            outputs = names
            for key in sorted(names):
                records.append(reduce_panel(run, primary, panels, key, side))
    return records


def summaries(records):
    entries = {}
    for row in records:
        entries.setdefault((row["study"], row["output"]), {})[row["domain"]] = row
    rows = []
    for (study, key), by_side in entries.items():
        a = [by_side[side] for side in SIDES]
        aggregate = min(t[f"{base}_disturbed"] for t in a for base in ("native", "pawr"))
        repeat = min(t[f"{base}_draw{j}"] for t in a for base in ("native", "pawr") for j in range(1, 4))
        clean = min(t[f"{base}_clean"] for t in a for base in ("native", "pawr"))
        effects = [t[f"{family}_{arm}"] for t in a for family in ("equal", "whole") for arm in ("D", "G")]
        measured = None not in effects
        rows.append(dict(study=study, output=key, aggregate=aggregate, repeat=repeat, clean=clean,
                         complete_ablations=measured, weakest_effect=min(effects) if measured else None,
                         passes=bool(aggregate>0 and repeat>0 and clean>=0 and measured and min(effects)>0)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    data = compare(args.root)
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    stats = summaries(data)
    print("Including diagnostic outputs and duplicate controls:", len(stats),
          "positive aggregates:", sum(t["aggregate"]>0 for t in stats),
          "positive repeats:", sum(t["repeat"]>0 for t in stats))
    for row in stats:
        if row["complete_ablations"] or row["repeat"]>0:
            print(row)


if __name__=="__main__":
    main()
