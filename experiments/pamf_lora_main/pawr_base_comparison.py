"""Aggregate frozen no-base replays. Run from the repository with
python -m experiments.pamf_lora_main.pawr_base_comparison [--csv PATH].
"""
import argparse
import csv
import json
from pathlib import Path

from .pawr_dose_comparison import ROOT, SIDES, effect


RUN = "20261212-phase1-pawr-base-withdrawal-lora-wisig-s2026122243-r01"
VERSIONS = ("time_conditional", "moment_independent")
PANELS = ("archive", "redraw")
ARMS = ("natural", "matched", "recompute", "whole")
CONTROLS = ("native", "pawr", "center")
BASE_FACTORS = (("phase", "no_phase"), ("base_removed", "plus_base"))


def load(side, root=ROOT):
    data = json.loads((root / RUN / f"{side}-source-u.json").read_text(encoding="utf8"))
    n = 6 if side == "wisig" else 2
    if (data["side"] != side or data["training_steps"] or data["hold"] != [450]*n
            or [p["group"] for p in data["panels"]] != list(range(n))
            or data["additional_draws"] != [3, 4, 5] or set(data["parents"]) != set(VERSIONS)):
        raise ValueError("Wrong replay role")
    return [p["results"] for p in data["panels"]]


def combine(groups, version, test=False, factors=BASE_FACTORS):
    parts = [row["methods"][version] for row in groups]

    def total(key, values=parts):
        return sum(p[key] for p in values)

    def vector(key, values=parts):
        return [sum(v) for v in zip(*(p[key] for p in values), strict=True)]

    out = {k: total(k, groups) for k in ("physical", "rows", "active", "low")}
    out.update(usage=vector("usage", groups), controls={k: total(k, [r["controls"] for r in groups]) for k in CONTROLS})
    out.update({k: total(k) for k in ("exclusive", "exclusive_lost", "both_ends_wrong", "both_ends_right", "new")})
    out.update({k: vector(k) for k in ("dose", "used", "missing")})
    table = {}
    for name in parts[0]["variants"]:
        values = [p["variants"][name] for p in parts]
        item = {"count": total("count", values)}
        for k in CONTROLS:
            item[k] = effect((a[k] for a in values), test and name == "full")
            if item[k]["delta"] != item["count"] - out["controls"][k]:
                raise ValueError("Wrong control count")
        table[name] = item
    out["variants"] = table
    for key, controls in zip(ARMS, (("natural_d", "natural_g"), ("matched_d", "matched_g"),
                                  ("refit_d", "refit_g"), ("endpoint_g", "endpoint_d")), strict=True):
        effects = []
        for j, name in enumerate(controls):
            value = effect((p[key][j] for p in parts), test and key != "whole")
            if value["delta"] != table["full"]["count"] - table[name]["count"]:
                raise ValueError(f"Wrong intervention {key} / {name}")
            effects.append(value)
        out[key] = effects
    for k, alt in factors:
        out[k] = effect((v[k] for v in parts), test)
        if out[k]["delta"] != table["full"]["count"] - table[alt]["count"]:
            raise ValueError(f"Wrong signal factor {k}")
    return out


def summary(groups, version, factors=BASE_FACTORS):
    records = {k: combine([p[k] for p in groups], version, k in PANELS, factors) for k in groups[0]}
    for name in PANELS:
        g = records[name]
        g["groups"] = [combine([p[name]], version, factors=factors) for p in groups]
        for key, item in g["variants"].items():
            for subset in (("1", "2", "3"), ("suburban", "urban")):
                if item["count"] != sum(records[f"{name}_{k}"]["variants"][key]["count"] for k in subset):
                    raise ValueError("The channel partition changed")
        if sum(g["missing"]):
            raise ValueError("Cannot claim energy matching for an empty direction")
    return records


def flatten(side, version, results):
    for panel in PANELS:
        g = results[panel]
        for key, item in g["variants"].items():
            out = dict(domain=side, method=version, panel=panel, output=key, physical=g["physical"],
                       observations=g["rows"], retained=item["count"], active=g["active"])
            for ref in CONTROLS:
                out[ref] = g["controls"][ref]
                for k in ("delta", "gain", "loss", "better", "worse"):
                    out[f"{ref}_{k}"] = item[ref][k]
                for draw in ("1", "2", "3", "urban", "suburban", "clean"):
                    name = f"{panel}_{draw}" if draw != "clean" else "clean"
                    out[f"{ref}_{draw}"] = results[name]["variants"][key][ref]["delta"]
            for group in ARMS:
                for j, label in enumerate(("D", "G")):
                    out[f"{group}_{label}"] = g[group][j]["delta"] if key == "full" else None
            yield out


def screen(results, panel):
    refs = ("native", "pawr")
    aggregate = min(x[panel]["variants"]["full"][ref]["delta"] for x in results for ref in refs)
    repeat = min(x[f"{panel}_{k}"]["variants"]["full"][ref]["delta"]
                 for x in results for ref in refs for k in (1, 2, 3))
    clean = min(x["clean"]["variants"]["full"][ref]["delta"] for x in results for ref in refs)
    margins = {a: min(b["delta"] for x in results for b in x[panel][a]) for a in ARMS}
    return dict(aggregate=aggregate, repeat=repeat, clean=clean, **margins,
                stable=aggregate > 0 and repeat > 0 and clean >= 0 and min(margins.values()) > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    data = {s: load(s, args.root) for s in SIDES}
    entries = []
    for version in VERSIONS:
        result = {s: summary(groups, version) for s, groups in data.items()}
        for panel in PANELS:
            print(version, panel, screen(result.values(), panel))
        for side, groups in result.items():
            entries.extend(flatten(side, version, groups))
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(entries[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(entries)


if __name__ == "__main__":
    main()
