"""Offline comparison of the 2223 and 2233 source-U waveforms and paired interventions."""
import argparse
import csv
import json
from math import comb
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "automation_reports" / "CV-SincNet"
RUNS = {2223: "20261212-phase1-pawr-dose-equations-lora-wisig-s2026122223-r01",
        2233: "20261212-phase1-pawr-orthogonal-dose-lora-wisig-s2026122233-r01"}
OLD = {2223: "fixed2203", 2233: "fixed2183"}
SIDES = ("wisig", "lora")
VIEWS = ("disturbed", "draw1", "draw2", "draw3", "suburban", "urban", "clean")
MODES = ("independent", "joint", "conditional")
BASES = ("native", "pawr", "guard", "previous", "center", "old")
FAMILIES = ("matched", "natural", "recompute", "whole", "standalone", "rescale_after_removal")
ARMS = ("D", "G")


def sign_flip(hist):
    """Two-sided exact randomization, flipping a physical packet and all its draws together."""
    diff = abs(sum((i - 6) * n for i, n in enumerate(hist)))
    if not diff:
        return 1.
    # Product of (1 + x**j)**n_j. Only the lower tail is needed by symmetry.
    counts = [hist[6-j] + hist[6+j] for j in range(1, 7)]
    left = (sum(j*n for j, n in enumerate(counts, 1)) - diff) // 2
    coeff = [1]
    for j, n in enumerate(counts, 1):
        if not n:
            continue
        out = [0] * min(left + 1, len(coeff) + j*n)
        for k in range(min(n, left//j) + 1):
            weight = comb(n, k)
            for i in range(min(len(coeff), len(out)-j*k)):
                out[i+j*k] += coeff[i]*weight
        coeff = out
    return 2 * sum(coeff) / (1 << sum(counts))


def effect(items, test=False):
    items = list(items)
    hist = [sum(v) for v in zip(*(a["hist"] for a in items), strict=True)]
    delta, gain, loss = (sum(a[key] for a in items) for key in ("delta", "recover", "harm"))
    if len(hist) != 13 or delta != gain - loss or delta != sum((i-6)*n for i, n in enumerate(hist)):
        raise ValueError("The paired changes do not add up")
    result = dict(delta=delta, gain=gain, loss=loss, better=sum(hist[7:]), worse=sum(hist[:6]))
    if test:
        result["p"] = sign_flip(hist)
    return result


def load(run, side, root=ROOT):
    d = json.loads((root / RUNS[run] / f"{side}-source-u.json").read_text(encoding="utf8"))
    if (d["side"] != side or d["primary"] != "joint" or tuple(d["modes"]) != MODES
            or len(d["actions"]) != 19 or d["hold"] != [450]*(6 if side == "wisig" else 2)
            or [p["group"] for p in d["panels"]] != list(range(len(d["hold"])))):
        raise ValueError("Incomplete or wrong-domain dose results")
    return d


def combine(rows, mode, run, test=False):
    r = [v["modes"][mode] for v in rows]

    def total(key, group=r):
        return sum(x[key] for x in group)

    def vector(key, group=r):
        return [sum(v) for v in zip(*(x[key] for x in group), strict=True)]

    record = {k: total(k, rows) for k in ("physical", "rows", "low", "active_count", "any_model",
                                          "all_counterfactuals", "extra_models")}
    record["usage"] = vector("center_usage", rows)
    for key in ("exclusive", "new", "solo_unique", "first_stage_use", "nonzero", "dose", "smaller",
                "larger", "saturation"):
        record[key] = total(key)
    for key in ("standalone_unique", "standalone_lost", "active", "movement", "coefficients", "missing"):
        record[key] = vector(key)
    record["geometry"] = {k: total(k, [g["geometry"] for g in r]) for k in r[0]["geometry"]}
    record["controls"] = {ref: total(OLD[run] if ref == "old" else ref, rows) for ref in BASES}
    table = {}
    for k in r[0]["variants"]:
        parts = [x["variants"][k] for x in r]
        entry = dict(count=total("count", parts))
        for label, count in record["controls"].items():
            ref = OLD[run] if label == "old" else label
            entry[label] = effect((g[ref] for g in parts), test and k == "full")
            if count + entry[label]["delta"] != entry["count"]:
                raise ValueError(f"Invalid contrast {k} vs {ref}")
        table[k] = entry
    record["variants"] = table
    for key in FAMILIES:
        record[key] = [effect((v[key][arm] for v in r), test and key != "whole") for arm in range(2)]
    for arm, suffix in enumerate(("d", "g")):
        for key, action in (("matched", "matched_"+suffix), ("natural", "natural_"+suffix),
                            ("recompute", "refit_"+suffix), ("whole", ("endpoint_g", "endpoint_d")[arm])):
            if table["full"]["count"] - table[action]["count"] != record[key][arm]["delta"]:
                raise ValueError(f"Wrong removal or retained arm {key}/{suffix}")
        if record["natural"][arm]["delta"] - record["matched"][arm]["delta"] != record["rescale_after_removal"][arm]["delta"]:
            raise ValueError("Redistributing energy was counted as a change in direction")
    return record


def summarize(d, run, mode):
    panels = [g["results"] for g in d["panels"]]
    out = {v: combine([p[v] for p in panels], mode, run, v == "disturbed") for v in VIEWS}
    out["groups"] = [combine([p["disturbed"]], mode, run) for p in panels]
    for key in d["actions"]:
        observed = out["disturbed"]["variants"][key]["count"]
        for parts in (("draw1", "draw2", "draw3"), ("suburban", "urban")):
            if observed != sum(out[v]["variants"][key]["count"] for v in parts):
                raise ValueError("Different totals in the view partitions")
    return out


def compare(root=ROOT):
    origin = {}
    for run in RUNS:
        for side in SIDES:
            data = load(run, side, root)
            check = [[tuple(g["results"][v][k] for k in ("rows", "physical", "native", "pawr", "guard",
                       "previous", "center", "center_usage", "active_count")) for v in VIEWS] for g in data["panels"]]
            if check != origin.setdefault(side, check):
                raise ValueError("Unmatched controls, enrollment or actions between operator families")
            for mode in MODES:
                yield (run, side, mode), summarize(data, run, mode)


def flatten(key, views):
    run, side, mode = key
    main = views["disturbed"]
    for output, item in main["variants"].items():
        row = dict(study=run, domain=side, dose_model=mode, output=output,
                   primary=int(mode == "joint" and output == "full"), physical=main["physical"],
                   observations=main["rows"], retained=item["count"], active_reference=main["active_count"])
        for ref in BASES:
            row[ref] = main["controls"][ref]
            for view in VIEWS:
                row[f"{ref}_{view}"] = views[view]["variants"][output][ref]["delta"]
            for stat in ("gain", "loss", "better", "worse"):
                row[f"{ref}_{stat}"] = item[ref][stat]
            row[f"{ref}_pp"] = round(100 * item[ref]["delta"] / main["rows"], 6)
        row["native_groups"] = " / ".join(str(g["variants"][output]["native"]["delta"]) for g in views["groups"])
        for family in FAMILIES:
            for arm, name in enumerate(ARMS):
                row[f"{family}_{name}"] = main[family][arm]["delta"] if output == "full" else None
        yield row


def score(rows):
    """Screen the six fitted models and keep oracle/ablation diagnostics separate."""
    scores = {}
    for run in RUNS:
        for mode in MODES:
            cuts = [rows[run, side, mode] for side in SIDES]

            def worst(views):
                return min(d[v]["variants"]["full"][k]["delta"] for v in views for d in cuts for k in ("native", "pawr"))

            def weakest(family):
                return min(a["delta"] for d in cuts for a in d["disturbed"][family])

            scorecard = dict(aggregate=worst(["disturbed"]), repeat=worst(VIEWS[1:4]), clean=worst(["clean"]),
                             **{f: weakest(f) for f in FAMILIES[:4]})
            scorecard["passed"] = scorecard["clean"] >= 0 and all(v > 0 for k, v in scorecard.items() if k != "clean")
            scores[run, mode] = scorecard
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = dict(compare(args.root))
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
            lines = [r for key, v in rows.items() for r in flatten(key, v)]
            writer = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(lines)
    for key, value in score(rows).items():
        print(*key, value)


if __name__ == "__main__":
    main()
