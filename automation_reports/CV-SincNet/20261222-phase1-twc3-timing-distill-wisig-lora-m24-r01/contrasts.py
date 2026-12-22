"""Matched six-view contrasts. Each sign is candidate minus reference."""
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FRQ = ROOT.parent/"20261222-phase1-twc3-frequency-track-wisig-lora-m24-r01"
SIDES = ("wisig", "lora")
VIEWS = ("clean", "practical_high", "practical_mid", "practical_low_suburban",
         "practical_high_urban", "practical_mid_urban", "practical_low_urban", "six")
PREFIX = "TSD" if "timing-distill" in ROOT.name else "LRP"


def read(folder, file):
    with (folder/file).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


counts, sizes = {}, {}
for work, tag in ((FRQ, "FRQ"), (ROOT, PREFIX)):
    for r in read(work, "scenes.csv"):
        if r["key"].startswith(tag) and r["view"] in VIEWS:
            key = r["key"], r["side"], r["view"]
            assert key not in counts
            counts[key] = int(r["correct"])
    for r in read(work, "costs.csv"):
        if r["row"].startswith(tag) and r["row"] == r["method"]:
            sizes[r["row"], r["side"]] = int(r["params"])


contrasts = []
def pair(factor, a, b):
    rec = dict(factor=factor, reference=a, candidate=b)
    for side in SIDES:
        dp = sizes[b, side]-sizes[a, side]
        assert rec.setdefault("delta_params", dp) == dp
        for v in VIEWS:
            rec[side+"_"+v] = counts[b, side, v]-counts[a, side, v]
        assert sum(rec[side+"_"+v] for v in VIEWS[1:-1]) == rec[side+"_six"]
    contrasts.append(rec)


if PREFIX == "TSD":
    pair("timing_and_schedule", "FRQ9", "TSD0")
    for i in range(6):
        pair("width_48_to_96", f"TSD{i}", f"TSD{i+6}")
    for i in (0, 1, 2, 6, 7, 8):
        pair("depth_2_to_4", f"TSD{i}", f"TSD{i+3}")
    for i in (0, 3, 6, 9):
        pair("soft_012_to_032", f"TSD{i}", f"TSD{i+1}")
        pair("late_aux_decay", f"TSD{i+1}", f"TSD{i+2}")
else:
    for i in (0, 3, 6, 9):
        pair("add_refinement", "FRQ9", f"LRP{i}")
        pair("projection", f"LRP{i}", f"LRP{i+1}")
        pair("soft_012_to_032", f"LRP{i+1}", f"LRP{i+2}")
    for i in range(3):
        pair("seven_vs_three", f"LRP{i+3}", f"LRP{i+6}")
        pair("interpolation", f"LRP{i+6}", f"LRP{i+9}")
with (ROOT/"contrasts.csv").open("w", encoding="utf8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(contrasts[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(contrasts)
for r in contrasts:
    print(r["factor"], r["reference"], r["candidate"],
          r["delta_params"], r["wisig_six"], r["lora_six"])
