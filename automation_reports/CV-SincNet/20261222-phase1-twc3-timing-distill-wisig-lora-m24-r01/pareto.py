"""Reproduce the three-objective comparison without access to examples or labels."""
import csv
from pathlib import Path
from fractions import Fraction


ROOT = Path(__file__).resolve().parent
with (ROOT/"threshold_003.csv").open(encoding="utf8",newline="") as file:
    rows = list(csv.DictReader(file))
for row in rows:
    for key in ("expanded_params","index_count","wisig_correct","lora_correct"):
        row[key] = int(row[key])


def dominates(a,b):
    av = (-a["expanded_params"],a["wisig_correct"],a["lora_correct"])
    bv = (-b["expanded_params"],b["wisig_correct"],b["lora_correct"])
    return all(x>=y for x,y in zip(av,bv)) and av!=bv


def retain(r):
    return min(Fraction(r["wisig_correct"],159271),Fraction(r["lora_correct"],28421))


compact = [r for r in rows if r["expanded_params"]<1000000 and r["index_count"]==0]
frontier = [r for r in compact if not any(dominates(x,r) for x in compact)]
frontier.sort(key=lambda r:(-retain(r),r["expanded_params"],r["version"]))
for r in frontier:
    r["minimum_retention_pct"] = 100*float(retain(r))
    r["both_above_mpa9"] = r["wisig_correct"]>157220 and r["lora_correct"]>27850
with (ROOT/"pareto.csv").open("w",encoding="utf8",newline="") as out:
    writer = csv.DictWriter(out,fieldnames=list(frontier[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(frontier)
print(len(compact),len(frontier),frontier[0]["version"])
