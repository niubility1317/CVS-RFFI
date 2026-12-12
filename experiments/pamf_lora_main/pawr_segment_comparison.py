"""Compare paired projection and coded direction studies from the archived counts alone."""
import argparse
import csv
import json
from pathlib import Path

from . import pawr_shape_comparison as c


RUNS = {2293: "20261213-phase1-pawr-packet-projection-lora-wisig-s2026122293-r01",
        2303: "20261213-phase1-pawr-coded-segments-lora-wisig-s2026122303-r01"}
VARIANTS = {2293: ("tangent", "decorrelated", "local"), 2303: ("pooled", "section", "context")}
LABELS = {"tangent": "V10 整包投影", "decorrelated": "V11 抵消与重合惩罚", "local": "V12 局部相位监督",
          "pooled": "V13 整包选方向", "section": "V14 分段选方向", "context": "V15 跨段证据与误修正代价"}


def read(root, number, side):
    data = json.loads((root/RUNS[number]/f"{side}-source-u.json").read_text(encoding="utf8"))
    coded = number == 2303
    expected = (960, 0, "section") if coded else (1800, 2400, "local")
    if ((data["train"], data["steps"], data["primary"]) != expected or data["side"] != side
            or data["hold"] != [450] or len(data["panels"]) != 1 or data["panels"][0]["group"] != 0
            or tuple(data["methods"]) != VARIANTS[number] or data["additional_draws"] != [15, 16, 17]
            or data["archive_seed"] != 2026122103 or data["seed"] != 2026120000+number
            or (coded and data["parent"] != RUNS[2293])):
        raise ValueError("Unmatched pilot, physical group, seed or projected parent")
    return data


def results(data):
    return {key: c.summary([data["panels"][0]["results"]], key) for key in data["methods"]}


def check_controls(first, second):
    left, right = (v["panels"][0]["results"] for v in (first, second))
    for label, item in left.items():
        for key in ("physical", "rows", "usage", "active", "controls", "low"):
            if right[label][key] != item[key]:
                raise ValueError(f"Paired controls differ on {label} in {key}")


def rows(root=c.ROOT):
    grouped = {}
    for number in RUNS:
        grouped[number] = {}
        for side in c.SIDES:
            value = read(root, number, side)
            if number == 2303:
                check_controls(read(root, 2293, side), value)
            grouped[number][side] = results(value)
            for key, summary in grouped[number][side].items():
                for record in c.flatten(side, key, summary):
                    record["experiment"] = number
                    record["version"] = LABELS[key].split()[0]
                    yield record
        for key in VARIANTS[number]:
            for panel in c.PANELS:
                print(key, panel, c.base.screen([z[key] for z in grouped[number].values()], panel))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=c.ROOT)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    table = list(rows(args.root))
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
