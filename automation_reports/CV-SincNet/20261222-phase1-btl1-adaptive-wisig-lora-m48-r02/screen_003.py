"""Retrospective DCR4 0.03% relative loss screen. Do not modify preregistered selectors."""
import csv
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = [
    "20261221-phase1-dcr4-tc1-wisig-lora-m32-r01",
    "20261221-phase1-dcr4-edit-wisig-lora-m32-r01",
    "20261221-phase1-dcr4-blocks-wisig-lora-m32-r01",
    "20261221-phase1-dcr4-rank-wisig-lora-m32-r01",
    "20261221-phase1-dcr4-tied-wisig-lora-m32-r02",
    "20261221-phase1-tca6-compact-wisig-lora-m24-r01",
    "20261221-phase1-tca6-dualframe-wisig-lora-m24-r01",
    "20261221-phase1-twc3-periodic-wisig-lora-m24-r01",
    "20261221-phase1-twc3-jacobian-wisig-lora-m24-r01",
    "20261222-phase1-twc3-multipath-wisig-lora-m24-r01",
    "20261222-phase1-rca5-delta-wisig-lora-m40-r01",
    "20261222-phase1-twc3-filtered-modes-wisig-lora-m24-r01",
    "20261222-phase1-twc3-frequency-track-wisig-lora-m24-r01",
    "20261222-phase1-twc3-cycle-modes-wisig-lora-m24-r01",
    "20261222-phase1-twc3-local-projection-wisig-lora-m24-r01",
    "20261222-phase1-twc3-timing-distill-wisig-lora-m24-r01",
    "20261222-phase1-rca5-bridge-wisig-lora-m24-r01",
    "20261222-phase1-rca5-decision-bridge-wisig-lora-m24-r01",
    "20261222-phase1-rca5-gain-bridge-wisig-lora-m48-r01",
    "20261222-phase1-twc3-shared-axial-wisig-lora-m24-r02",
    "20261222-phase1-rca5-field-bridge-wisig-lora-m48-r01",
    "20261222-phase1-btf23-tc-transfer-wisig-lora-m48-r01",
    "20261222-phase1-btf23-factor-wisig-lora-m48-r01",
    "20261222-phase1-btr1-student-wisig-lora-m48-r02",
    "20261222-phase1-btl1-residual-wisig-lora-m48-r01",
    "20261222-phase1-btl1-split-wisig-lora-m48-r01",
    "20261222-phase1-btl1-adaptive-wisig-lora-m48-r02"
]
BASE = {"wisig":159271,"lora":28421}
SIZES = {"wisig":33600,"lora":6000}
VIEWS = {"practical_high","practical_mid","practical_low_suburban",
         "practical_high_urban","practical_mid_urban","practical_low_urban"}


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def screen():
    result = []
    for run in RUNS:
        folder = ROOT.parent/run
        keys = json.loads((folder/"experiment.json").read_text(encoding="utf8"))["aliases"]
        scenes = records(folder/"scenes.csv")
        sizes = {(r["side"],r["row"]):r for r in records(folder/"costs.csv") if r["method"]==r["row"]}
        codes = {}
        if (folder/"storage.csv").exists():
            codes = {(r["side"],r["key"]):r for r in records(folder/"storage.csv")}
        for k in keys:
            refs = {s:int(sizes[s,k]["params"]) for s in BASE}
            assert len(set(refs.values()))==1
            coeff = refs["wisig"]
            indices,expanded = 0,coeff
            if codes:
                for s in BASE:
                    assert int(codes[s,k]["independent_coefficients"])==coeff
                indices = int(codes["wisig",k]["index_count"])
                expanded = int(codes["wisig",k]["expanded_weights"])
                assert all(int(codes[s,k]["index_count"])==indices and
                           int(codes[s,k]["expanded_weights"])==expanded for s in BASE)
            row = dict(version=k,run=run,expanded_params=expanded,independent_floats=coeff,
                       index_count=indices,total_state_bytes=sum(int(sizes[s,k]["state_bytes"]) for s in BASE))
            for s,count in BASE.items():
                lines = [r for r in scenes if r["key"]==k and r["side"]==s]
                changed = [r for r in lines if r["view"] in VIEWS]
                assert len(changed)==6 and {r["view"] for r in changed}==VIEWS
                assert all(int(r["n"])==SIZES[s] for r in changed)
                actual = sum(int(r["correct"]) for r in changed)
                assert actual==next(int(r["correct"]) for r in lines if r["view"]=="six")
                row[s+"_correct"] = actual
                row[s+"_accuracy"] = 100*actual/(6*SIZES[s])
                row[s+"_net"] = actual-count
                row[s+"_relative_pct"] = 100*(actual-count)/count
                row[s+"_shortfall"] = max(0,count-(3*count)//10000-actual)
                row[s+"_pass"] = 10000*(count-actual)<=3*count
            row["passes_003"] = all(row[s+"_pass"] for s in BASE)
            row["nondecrease"] = all(row[s+"_net"]>=0 for s in BASE)
            row["submillion"] = expanded<1000000 and indices==0
            row["meets_both"] = row["passes_003"] and row["submillion"]
            result.append(row)
    assert len({r["version"] for r in result})==len(result)
    return result


def worst(row):
    return min(Fraction(row[s+"_correct"],x) for s,x in BASE.items())


if __name__=="__main__":
    rows = screen()
    rank = lambda r:(r["expanded_params"],-worst(r),r["version"][:3],int(r["version"][3:]))
    with (ROOT/"threshold_003.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    valid = [r for r in rows if r["passes_003"]]
    models = sorted([r for r in valid if not r["index_count"]],key=rank)
    stored = sorted([r for r in valid if r["index_count"]],key=lambda r:(r["total_state_bytes"],-worst(r)))
    compact = sorted([r for r in rows if r["submillion"]],key=lambda r:(-worst(r),r["version"]))
    info = dict(base=BASE,allowed_loss={s:(3*n)//10000 for s,n in BASE.items()},
                minimum={s:n-(3*n)//10000 for s,n in BASE.items()},tested=len(rows),
                structural_pass=[r["version"] for r in models],
                indexed_pass=[r["version"] for r in stored],submillion_count=len(compact),
                best_submillion=compact[0]["version"],joint=[r["version"] for r in models if r["meets_both"]])
    (ROOT/"threshold_003.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print(json.dumps(info))
