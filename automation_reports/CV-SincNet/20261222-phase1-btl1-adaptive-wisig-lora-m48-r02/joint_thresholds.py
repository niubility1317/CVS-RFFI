"""Cross-check each joint architecture under both thresholds using integer test counts."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIDES = {"wisig": 33600, "lora": 6000}
TEST = {"practical_high", "practical_mid", "practical_low_suburban",
        "practical_high_urban", "practical_mid_urban", "practical_low_urban"}


def read(folder, filename):
    with (folder/filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def baseline(run, key):
    records = read(HERE.parent/run, "scenes.csv")
    result = {}
    for side, n in SIDES.items():
        group = [r for r in records if r["key"] == key and r["side"] == side]
        views = [r for r in group if r["view"] in TEST]
        assert len(views) == 6 and {r["view"] for r in views} == TEST
        assert all(int(r["n"]) == n for r in views)
        count = sum(int(r["correct"]) for r in views)
        assert [int(r["correct"]) for r in group if r["view"] == "six"] == [count]
        result[side] = count
    return result


SFX = baseline("20261221-phase1-lcd6-shared-front-wisig-lora-m12-r02", "SFX5")
DCR = baseline("20261221-phase1-sfx5-curve-guard-wisig-lora-m24-r01", "DCR4")
sfx_min = {s: v-v//10000 for s, v in SFX.items()}
dcr_min = {s: v-v*3//10000 for s, v in DCR.items()}
rows = []
for item in read(HERE, "threshold_003.csv"):
    row = dict(version=item["version"], params=int(item["expanded_params"]),
               indices=int(item["index_count"]))
    for s in SIDES:
        c = int(item[s+"_correct"])
        row[s+"_correct"] = c
        row[s+"_sfx_delta"] = c-SFX[s]
        row[s+"_dcr_delta"] = c-DCR[s]
        row[s+"_sfx_missing"] = max(0, sfx_min[s]-c)
        row[s+"_dcr_missing"] = max(0, dcr_min[s]-c)
    row["sfx_001"] = all(row[s+"_sfx_missing"] == 0 for s in SIDES)
    row["dcr_003"] = all(row[s+"_dcr_missing"] == 0 for s in SIDES)
    assert str(row["dcr_003"]) == item["passes_003"]
    row["both"] = row["sfx_001"] and row["dcr_003"]
    row["nondecreasing_dcr"] = all(row[s+"_dcr_delta"] >= 0 for s in SIDES)
    row["under_million"] = row["params"] < 1000000 and row["indices"] == 0
    row["accepted_small"] = row["under_million"] and row["both"]
    rows.append(row)
assert len(rows) == len({r["version"] for r in rows})
with (HERE/"joint_thresholds.csv").open("w", encoding="utf8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
rank = lambda x: (x["params"], -x["wisig_correct"], -x["lora_correct"])
print(json.dumps(dict(sfx=SFX, dcr=DCR, sfx_min=sfx_min, dcr_min=dcr_min, tested=len(rows),
                      small=sum(r["under_million"] for r in rows),
                      passed=[r["version"] for r in sorted(rows, key=rank) if r["both"] and not r["indices"]],
                      accepted=[r["version"] for r in rows if r["accepted_small"]])))
