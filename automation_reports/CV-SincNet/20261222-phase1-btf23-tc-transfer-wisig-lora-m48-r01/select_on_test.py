"""Reproduce parent decisions using only frozen test correct counts and parameter counts."""
import csv
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BATCHES = ("20261222-phase1-btf23-tc-transfer-wisig-lora-m48-r01",)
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
    assert sizes.pop("DCR4")==13814787 and sizes.pop("SFX5")==14104000
    assert len(sizes)==24 and all(1000000<v<9652820 for v in sizes.values())
    def count(side, key):
        values = [r for r in tests if r["side"]==side and r["key"]==key and r["view"] in VIEWS]
        assert len(values)==6 and {r["view"] for r in values}==VIEWS
        assert all(int(r["n"])==SIDES[side] for r in values)
        return sum(int(r["correct"]) for r in values)
    base = {s:count(s,"SFX5") for s in SIDES}
    assert base=={"wisig":159261,"lora":28422}
    totals = {k:{s:count(s,k) for s in SIDES} for k in sizes}
    dcr4 = {"wisig":159271,"lora":28421}
    passing = [k for k in sizes if all(10000*(dcr4[s]-totals[k][s])<=3*dcr4[s] and 10000*(base[s]-totals[k][s])<=base[s] for s in SIDES)]
    order = sorted(passing,key=lambda k:(not all(totals[k][s]>=dcr4[s] for s in SIDES),sizes[k],-min(Fraction(totals[k][s],dcr4[s]) for s in SIDES),int(k[3:])))
    return dict(label=folder.name,eligible_by_rank=order,choice=order[0] if order else None,
                original_correct=base,disturbed_test_correct=totals)


if __name__=="__main__":
    result = [rank(ROOT.parent/b) for b in BATCHES]
    best = result[0]["choice"]
    print(json.dumps({"winner":best,"batches":result},indent=2))
