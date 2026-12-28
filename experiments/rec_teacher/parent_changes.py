"""Score-side only. Recover the complete raw/parent/child correctness contingency."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import numpy as np

WIFI = "20261228-phase1-wisig-crop24-cde-m3-r01/E/per_seed.csv"
LORA = "20261223-phase1-pgt2-paper-wisig-lora-m20-r01/lora/main/per_seed.csv"


def read(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parent_counts(root,side):
    if side=="wisig":
        return {(r["pop"],r["scene"],r["seed"]):tuple(int(r[k]) for k in ("n","R","E","fixRE","harmRE"))
                for r in read(root/WIFI)}
    rows=read(root/LORA)
    direct={(r["population"],r["view"],r["seed"]):int(r["correct"]) for r in rows if r["output"]=="Raw"}
    return {k:(int(r["n"]),direct[k],int(r["correct"]),int(r["fix"]),int(r["harm"]))
            for r in rows if r["output"]=="PGT2" for k in [(r["population"],r["view"],r["seed"])]}


def decompose(r,parent):
    n,raw,base,bfix,bharm=parent
    assert n==int(r["n"]) and raw+bfix-bharm==base
    for k,expected in (("raw",raw),("reference",base)):
        assert abs(float(r[k])*n/100-expected)<1e-6,(r["view"],k)
    # Raw, original PAGR, child: 1 indicates correct. The old success or failure is immutable.
    lost=int(r["lost_reference_fixes"])
    rescued=int(r["fix"])-bfix+lost
    inherited_harm=int(r["parent_harm"])-lost
    recovered=int(r["parent_fix"])-rescued
    table={"000":n-raw-bfix-rescued,"001":rescued,"010":lost,"011":bfix-lost,
           "100":bharm-recovered,"101":recovered,"110":inherited_harm,"111":raw-bharm-inherited_harm}
    assert min(table.values())>=0 and sum(table.values())==n
    assert table["110"]+table["100"]==int(r["harm"])
    assert sum(x for k,x in table.items() if k.endswith("1"))==round(float(r["acc"])*n/100)
    assert rescued+recovered-lost-inherited_harm==round((float(r["acc"])-float(r["reference"]))*n/100)
    return table


def analyze(root,side,folder):
    parent=parent_counts(root,side)
    events=[]
    pooled=defaultdict(lambda:defaultdict(int))
    for r in read(folder/"paired.csv"):
        if r["view"]=="clean":
            continue
        tab=decompose(r,parent[(r["pop"],r["view"],r["seed"])])
        events.append(dict(arm=r["arm"],pop=r["pop"],view=r["view"],seed=r["seed"],
                           **{"correct_"+k:v for k,v in tab.items()}))
        for k,v in tab.items():
            pooled[r["arm"],r["pop"]][k]+=v
    by_rx=defaultdict(lambda:defaultdict(list))
    for r in read(folder/"strata.csv"):
        if r["axis"]=="rx" and r["view"]!="clean":
            by_rx[r["arm"],r["pop"]][r["group"]].append(float(r["acc"])-float(r["reference"]))
    results=[]
    for key,t in pooled.items():
        groups=by_rx[key]
        assert all(len(v)==18 for v in groups.values())
        d=np.asarray([mean(groups[g]) for g in sorted(groups)])
        # Keep all views and readouts of one receiver together.
        rng=np.random.default_rng(20261228)
        lo,hi=np.percentile(rng.choice(d,(10000,len(d))).mean(1),[2.5,97.5])
        net=t["001"]+t["101"]-t["010"]-t["110"]
        assert abs(100*net/sum(t.values())-d.mean())<1e-7
        results.append(dict(arm=key[0],pop=key[1],judgments=sum(t.values()),
             rescued_both_wrong=t["001"],recovered_raw=t["101"],lost_parent_fixes=t["010"],
             damaged_both_correct=t["110"],net_vs_parent=net,
             parent_fix_retention_pct=100*t["011"]/(t["010"]+t["011"]),
             rx_improved=int((d>0).sum()),rx_total=len(d),worst_rx_delta_pp=d.min(),
             delta_pp=d.mean(),rx_interval_low_pp=lo,rx_interval_high_pp=hi))
    write(folder/"correctness.csv",events)
    write(folder/"parent_changes.csv",results)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("id")
    ap.add_argument("side",choices=("wisig","lora"))
    a=ap.parse_args()
    destination=a.root/"automation_reports/CV-SincNet"
    analyze(destination,a.side,destination/a.id/a.side)
