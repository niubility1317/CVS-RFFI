"""Combine locked same-panel evaluations, separating shared fits from deployment gains."""
import csv
import json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = [HERE.parent/"20261222-phase1-pagr-direct-wisig-lora-m144-r01", HERE.parent/"20261222-phase1-pagr-edit-balance-wisig-lora-m192-r01", HERE]
BASE = (158926,28279)
N = (201600,36000)


def read_csv(file):
    with file.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def write_csv(file,rows):
    with file.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def balance(row):
    w,l = (int(row[s+"_correct"]) for s in ("wisig","lora"))
    return (-min(Fraction(w,BASE[0]),Fraction(l,BASE[1])),
            -Fraction(w,N[0])-Fraction(l,N[1]),int(row["key"][3:]),row["key"][:3])


def chosen(rows):
    ok = [r for r in rows if r["strict"]=="True"]
    return min(ok,key=lambda r:(int(r["steps"]),*balance(r))) if ok else min(rows,key=balance)


rows = []
scenes = {}
for batch,(dest,count) in enumerate(zip(REPORTS,[72,96,48],strict=True),1):
    table = read_csv(dest/"comparison.csv")
    assert len(table)==count
    for x in table:
        if "late_gain" not in x:
            x["late_gain"]=x["edit_gain"]
        x["batch"]=batch
        x["fit"]="C"+str(int(x["key"][3:])//6) if batch==1 else "C"+str(int(x["center"][3:])//6)
        x["reference"]="BAG42"
        x["run"]=dest.name
        assert int(x["parameters"])==559019
        assert x["strict"]==str(all(int(x[s+"_net"])>0 for s in ("wisig","lora")))
        rows.append(x)
    for item in read_csv(dest/"scenes.csv"):
        if item["key"]=="BAG42":
            continue
        scenes[(item["key"],item["side"],item["view"])]=item
by_key={r["key"]:r for r in rows}
assert len(by_key)==216 and len(scenes)==216*2*8
assert len({r["fit"] for r in rows})==12
for r in rows:
    for s,n,b in zip(("wisig","lora"),N,BASE,strict=True):
        rec=scenes[r["key"],s,"six"]
        assert int(rec["correct"])==int(r[s+"_correct"])==int(r[s+"_net"])+b
        assert int(rec["n"])==n
        assert int(r[s+"_net"])==int(rec["fix"])-int(rec["harm"])
        assert int(r[s+"_correct"])==sum(int(v["correct"]) for (k,side,view),v in scenes.items()
                                         if k==r["key"] and side==s and view not in ("clean","six"))
winners=[r for r in rows if r["strict"]=="True"]
ordered=sorted(rows,key=lambda r:(r["strict"]!="True",int(r["steps"]) if r in winners else 0,*balance(r)))
leader=chosen(rows)
weak=min(rows,key=balance)
average=max(rows,key=lambda r:float(r["mean_acc"]))
write_csv(HERE/"all_216.csv",ordered)
write_csv(HERE/"all_scenes.csv",list(scenes.values()))
info=dict(winner=leader["key"],strict=[r["key"] for r in ordered if r in winners],
          nondecreasing=[r["key"] for r in ordered if r["nondecreasing"]=="True"],
          best_balance=weak["key"],highest_mean=average["key"],
          best_wisig=max(rows,key=lambda r:int(r["wisig_correct"]))["key"],
          best_lora=max(rows,key=lambda r:int(r["lora_correct"]))["key"],
          per_teacher={})
out=[]
for name in ("LCF1","SFX5","RCA5"):
    group=[r for r in rows if r["teacher"]==name]
    matched=[r for r in group if r["batch"]!=3]
    assert len(matched)==56
    info["per_teacher"][name]=dict(n=len(group),best=chosen(group)["key"],
       strict=sum(r in winners for r in group),matched_best=chosen(matched)["key"],
       matched_strict=sum(r in winners for r in matched))
    for which,c in (("全部",group),("等量",matched)):
        r=chosen(c)
        out.append((which,name,r["key"],r["steps"],r["wisig_net"],r["lora_net"],len(c),sum(x in winners for x in c)))
(HERE/"overall_selection.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
print(info)
print(*out,sep="\n")
