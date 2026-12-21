"""Rebuild public result tables from independently scored summary files, no IQ or truth access."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

DST = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1])
KEYS = ["PKD"+str(i) for i in range(9)]
CONTROLS = ("SFX5",)
SIDES = ("wisig","lora")
VIEWS = ("clean","practical_high","practical_mid","practical_low_suburban",
         "practical_high_urban","practical_mid_urban","practical_low_urban","six")


def read(name):
    return json.loads((ROOT/(name+".json")).read_text(encoding="utf8"))


def save(name, rows):
    with (DST/(name+".csv")).open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


orig = read("reference")
metric, pairs = {}, {}
scenes, strata, costs, changes, held, histories, table = [],[],[],[],[],[],[]
for side,n in zip(SIDES, (33600,6000),strict=True):
    rows = metric[side] = {"LCD6": orig[side]["summary"]}
    for k in CONTROLS:
        rows[k] = read(side+"/"+k+"/metrics")["summary"]
    pair = pairs[side] = read(side+"/contrasts")
    for key in KEYS:
        path = side+"/"+key+"/"
        meta = read(path+"frozen")
        score = read(path+"metrics")
        end = read(path+"complete")
        assert meta["side"] == end["side"] == score["side"] == side
        assert meta["key"] == end["arm"] == score["arm"] == key
        assert meta["steps"] == (200,200,200,600,200,200,200,600,0)[KEYS.index(key)] and not any(meta[z] for z in ("U_label_reads","target_reads","f_updated"))
        assert end["truth_read"] is False and end["views"] == list(VIEWS[:7])
        rows[key] = score["summary"]
        pair[key]["LCD6"] = read(path+"paired")
        assert meta["parameters"] == (719793,619185,486873,486873,719793,619185,486873,486873,486873)[KEYS.index(key)]
        assert meta["real_scalars"]<1000000 and meta["state_bytes"]==4*meta["real_scalars"]
        assert len(meta["history"])==meta["steps"]//200
        if meta["history"]:
            for ep, vals in enumerate(meta["history"],1):
                histories.extend(dict(side=side,key=key,guided=meta["guide"],section=meta["sections"][ep-1],objective=name,value=val)
                                 for name,val in zip(meta["names"],vals,strict=True))
        timing = read(path+"cost")
        t = timing["measurements"]
        assert t[key]["parameters"] == meta["parameters"] and t["LCD6"]["parameters"] == 22015160
        for tag,item in t.items():
            costs.append(dict(side=side,row=key,method=tag,params=item["parameters"],
                   state_bytes=item["state_bytes"],file_bytes=meta["file_bytes"] if tag==key else (read(side+"/SFX5/frozen")["file_bytes"] if tag=="SFX5" else orig[side]["size"]),
                   module_MACs=item["module_MACs"],g_p50=item["g_ms"][0],g_p95=item["g_ms"][1],
                   gf_p50=item["gf_ms"][0],gf_p95=item["gf_ms"][1],gpu=timing["gpu"],
                   speed_pct=100*(1-item["g_ms"][0]/t["LCD6"]["g_ms"][0])))
        diag=read(path+"held")
        assert set(diag)==set(VIEWS[1:7])
        for v,d in diag.items():
            assert d["n"]==300 and d["matches"]<=300
            held.append(dict(side=side,key=key,view=v,**d))
        for v,axes in score["details"].items():
            for field,sub in axes.items():
                assert sum(g["restored"]["n"] for g in sub.values())==rows[key][v]["restored"]["n"]
                for value,items in sub.items():
                    z=items["restored"]
                    strata.append(dict(side=side,key=key,view=v,axis=field,group=value,
                          correct=z["correct"],n=z["n"],acc=z["acc"],raw=items["raw"]["acc"],
                          macro_f1=z.get("macro_f1"),fix=z["fix"],harm=z["harm"]))
    pair["SFX5"] = {"LCD6":read(side+"/SFX5/paired")}
    for k,views in rows.items():
        assert sum(views[v]["restored"]["correct"] for v in VIEWS[1:7])==views["six"]["restored"]["correct"]
        for v in VIEWS:
            val,raw=views[v]["restored"],views[v]["raw"]
            d=pair[k]["LCD6"][v] if k!="LCD6" else {}
            assert val["n"]==n*(6 if v=="six" else 1)
            assert raw["correct"]==rows["LCD6"][v]["raw"]["correct"]
            assert val["correct"]-raw["correct"]==val["fix"]-val["harm"]
            scenes.append(dict(side=side,key=k,view=v,correct=val["correct"],n=val["n"],acc=val["acc"],
                     macro_f1=val["macro_f1"],raw=raw["acc"],fix=d.get("fix"),harm=d.get("harm"),
                     net=d.get("net"),changed=d.get("changed"),delta_pp=d.get("pp")))
    for k,other in pair.items():
        for ref,views in other.items():
            for v,d in views.items():
                assert d["net"]==d["fix"]-d["harm"]==sum(d["tx"])==sum(d["rx"].values())
                assert d["net"]==rows[k][v]["restored"]["correct"]-rows[ref][v]["restored"]["correct"]
                changes.append(dict(side=side,key=k,reference=ref,view=v,fix=d["fix"],harm=d["harm"],
                      net=d["net"],changed=d["changed"],delta_pp=d["pp"],lower=d["ci95"][0],upper=d["ci95"][1]))

rng=np.random.default_rng(20261221)
for k in KEYS:
    params=[c["params"] for c in costs if c["method"]==k]
    assert len(params)==2 and len(set(params))==1
    before=[orig[s]["summary"]["six"]["restored"]["acc"] for s in SIDES]
    acc=[metric[s][k]["six"]["restored"]["acc"] for s in SIDES]
    clean=[pairs[s][k]["LCD6"]["clean"]["pp"] for s in SIDES]
    draws=[]
    for s,total in zip(SIDES,(201600,36000),strict=True):
        counts=np.array(list(pairs[s][k]["LCD6"]["six"]["rx"].values()))
        assert len(counts)==(7 if s=="wisig" else 15)
        draws.append(100*counts[rng.integers(len(counts),size=(20000,len(counts)))].sum(1)/total)
    lo,hi=np.percentile(.5*(draws[0]+draws[1]),[2.5,97.5])
    shrink=100*(1-params[0]/22015160)
    table.append(dict(key=k,params=params[0],vs_SFX5_pct=100*(1-params[0]/14104000),vs_LCD6_pct=shrink,wisig=acc[0],lora=acc[1],
         equal_mean=np.mean(acc),wisig_pp=acc[0]-before[0],lora_pp=acc[1]-before[1],
         equal_pp=np.mean(acc)-np.mean(before),lower=lo,upper=hi,
         wisig_clean_pp=clean[0],lora_clean_pp=clean[1],
         wisig_vs_SFX5_pp=pairs["wisig"][k]["SFX5"]["six"]["pp"],lora_vs_SFX5_pp=pairs["lora"][k]["SFX5"]["six"]["pp"],
         pass_point=params[0]<1000000 and all(t>b for t,b in zip(acc,before))))
for name,values in (("comparison",table),("scenes",scenes),("paired",changes),("costs",costs),
                    ("strata",strata),("held",held),("training",histories)):
    save(name,values)
    print(name,len(values))
