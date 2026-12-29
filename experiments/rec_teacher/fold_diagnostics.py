"""Export paired net corrections from one side's existing source-V reports to CSV."""
import argparse
import csv
import json
from pathlib import Path
import sys

SCENES = ("clean", "practical_high", "practical_mid", "practical_low_suburban",
          "practical_high_urban", "practical_mid_urban", "practical_low_urban")
RADIOS = {"wisig": (1, 3, 4, 6, 8), "lora": (0, 1, 2, 3, 4)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit(runs, side, writer):
    n = {"wisig": 1080, "lora": 600}[side]
    writer.writerow(["side", "batch", "arm", "field", "view", "n", "parent_fix", "parent_harm",
                     *(f"rx_{rx}" for rx in RADIOS[side])])
    for batch in ("stack", "rank", "committee"):
        run = f"20261230-phase1-pagr-{batch}-{side}-m6-r01"
        folder = runs / run / side
        arms = read(folder / "selected.json")
        folds = read(folder / "excluded.json")
        if folds["run"] != run or len(arms["results"]) != 6 or arms["results"].keys() != folds["results"].keys():
            raise ValueError(f"Incomplete folds for {run}")
        for field, index, name in (("full", arms, "validation"), ("held", folds, "excluded")):
            if index["side"] != side or index["query_reads"] != 0:
                raise ValueError(f"Source boundary for {run}")
            for arm, stats in index["results"].items():
                file = folder / arm / (name + ".json")
                entry = read(file)
                if entry["side"] != side or entry["arm"] != arm or set(entry["views"]) != set(SCENES):
                    raise ValueError(f"Wrong identity or incomplete views for {file}")
                totals = [0] * 5
                for key in SCENES:
                    row = entry["views"][key]
                    by_rx = row["by_rx"]
                    if row["excluded"] != (field == "held") or row["n"] != n or len(by_rx) != 5:
                        raise ValueError(f"Validation field mismatch for {file}")
                    if sum(by_rx) != row["parent_fix"] - row["parent_harm"]:
                        raise ValueError(f"Unbalanced counts for {file}")
                    writer.writerow([side, batch, arm, field, key, n, row["parent_fix"], row["parent_harm"], *by_rx])
                    if key != "clean":
                        totals = [x + y for x, y in zip(totals, by_rx)]
                if totals != [round(delta * 6 * n / 5) for delta in stats["per_rx"]]:
                    raise ValueError(f"Invalid group order or counts for {file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=RADIOS)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    emit(args.runs, args.side, csv.writer(sys.stdout, lineterminator="\n"))
