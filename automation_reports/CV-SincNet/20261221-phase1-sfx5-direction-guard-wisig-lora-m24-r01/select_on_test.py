"""Reproduce parent decisions using only frozen test correct counts and parameter counts."""
import csv
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BATCHES = (
    "20261221-phase1-sfx5-decision-guard-wisig-lora-m24-r01",
    "20261221-phase1-sfx5-direction-guard-wisig-lora-m24-r01",
    "20261221-phase1-sfx5-curve-guard-wisig-lora-m24-r01",
)
SIDES = {"wisig":33600,"lora":6000}
VIEWS = {"practical_high","practical_mid","practical_low_suburban",
         "practical_high_urban","practical_mid_urban","practical_low_urban"}


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def rank(folder):
    tests = rows(folder/"scenes.csv")
    sizes = {}
    for item in rows(folder/"costs.csv"):
        key = item["method"]
        assert sizes.setdefault(key,int(item["params"]))==int(item["params"])
    assert len(sizes)==13 and sizes.pop("SFX5")==14104000
    def count(side, key):
        values = [r for r in tests if r["side"]==side and r["key"]==key and r["view"] in VIEWS]
        assert len(values)==6 and {r["view"] for r in values}==VIEWS
        assert all(int(r["n"])==SIDES[side] for r in values)
        return sum(int(r["correct"]) for r in values)
    base = {s:count(s,"SFX5") for s in SIDES}
    assert base=={"wisig":159261,"lora":28422}
    totals = {k:{s:count(s,k) for s in SIDES} for k in sizes}
    passing = [k for k in sizes if all(10000*(base[s]-totals[k][s])<=base[s] for s in SIDES)]
    order = sorted(passing,key=lambda k:(sizes[k],-min(Fraction(totals[k][s],base[s]) for s in SIDES),k))
    return dict(label=folder.name,eligible_by_rank=order,choice=order[0] if order else None,
                original_correct=base,disturbed_test_correct=totals)


if __name__=="__main__":
    result = [rank(ROOT.parent/b) for b in BATCHES]
    best = next(r["choice"] for r in reversed(result) if r["choice"] is not None)
    print(json.dumps({"winner":best,"batches":result},indent=2))
