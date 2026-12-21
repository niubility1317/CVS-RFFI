"""Aggregate the downloaded, independently scored N607 summaries. Reads no training or test IQ."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

DEST = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1])
SIDES = ("wisig", "lora")
KEYS = [f"PDP{i}" for i in range(5)]+[f"LCD{i}" for i in range(8)]
VIEWS = ["clean","practical_high","practical_mid","practical_low_suburban",
         "practical_high_urban","practical_mid_urban","practical_low_urban","six"]


def read(path):
    return json.loads((ROOT / (path+".json")).read_text(encoding="utf8"))


def save(name, rows):
    with (DEST / (name+".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


references = read("reference")
pairs = {s:read(s+"/paired") for s in SIDES}
costs, detail, groups, agreement, contrasts, summary = [], [], [], [], [], []
records = {}
for side, n in zip(SIDES, (33600, 6000), strict=True):
    records[side] = rows = {k:v["summary"] for k,v in references[side].items()}
    timings = read(side+"/cost")["measurements"]
    action = read(side+"/actions")
    held = read(side+"/held")
    for k in KEYS:
        path = side+"/"+k+"/"
        r = read(path+"metrics")
        f = read(path+"frozen")
        end = read(path+"complete")
        assert f["key"] == r["arm"] == end["arm"] == k and f["side"] == r["side"] == side
        assert not (end["truth_read"] or f["target_reads"] or f["U_label_reads"] or f["f_updated"])
        assert f["parameters"] == timings[k]["parameters"]
        assert end["views"] == VIEWS[:-1]
        rows[k] = r["summary"]
        for v, axes in r["details"].items():
            for axis, labels in axes.items():
                assert sum(q["restored"]["n"] for q in labels.values()) == rows[k][v]["restored"]["n"]
                for item, q in labels.items():
                    val = q["restored"]
                    groups.append(dict(side=side, key=k, view=v, axis=axis, group=item,
                            correct=val["correct"], n=val["n"], acc=val["acc"],
                            macro_f1=val.get("macro_f1"), raw=q["raw"]["acc"],
                            fix=val["fix"], harm=val["harm"]))
        variant = f["base_variant"]
        for view in VIEWS:
            block = VIEWS[1:-1] if view == "six" else [view]
            a = np.asarray([t[variant] for tag,t in action.items() if tag.split("__")[-1] in block]).sum(0)
            assert a[3] == n*len(block)
            diag = [held[v][k] for v in block if v != "clean"]
            def count(field):
                return sum(q[field] for q in diag)
            agreement.append(dict(side=side, key=k, view=view, decisions=a[3],
                    same_action=a[0], same_fallback=a[1], active=a[2],
                    held_n=count("n"), held_agree=count("agree"), held_same_action=count("action_match"),
                    held_same_fallback=count("fallback_match"), held_active=count("active"),
                    held_relative_rms_pct=count("relative_rms_pct")/len(diag) if diag else None))
    for k, t in timings.items():
        size = references[side][k]["file_bytes"] if k in references[side] else read(side+"/"+k+"/frozen")["file_bytes"]
        costs.append(dict(side=side,key=k,params=t["parameters"],state_bytes=t["state_bytes"],
                  file_bytes=size,module_MACs=t["module_MACs"],n=t["n"],
                  g_median_ms=t["g_ms"][0],g_p95_ms=t["g_ms"][1],
                  gf_median_ms=t["gf_ms"][0],gf_p95_ms=t["gf_ms"][1]))
    for k, record in rows.items():
        ref = "PDV4" if k.startswith("PDP") else "LCF1"
        assert sum(record[v]["restored"]["correct"] for v in VIEWS[1:-1]) == record["six"]["restored"]["correct"]
        for v in VIEWS:
            z = record[v]["restored"]
            raw = record[v]["raw"]
            assert raw["correct"] == rows["LCF1"][v]["raw"]["correct"]
            assert z["n"] == n*(6 if v=="six" else 1)
            assert z["correct"] - raw["correct"] == z["fix"] - z["harm"]
            d = pairs[side][k][ref][v] if k in KEYS else {}
            detail.append(dict(side=side,key=k,view=v,n=z["n"],correct=z["correct"],acc=z["acc"],
                     macro_f1=z["macro_f1"],raw=raw["acc"],fix_raw=z["fix"],harm_raw=z["harm"],
                     reference=ref if d else None,fix=d.get("fix"),harm=d.get("harm"),net=d.get("net"),
                     changed=d.get("changed"),delta_pp=d.get("pp")))
    for k, base in pairs[side].items():
        for ref, pair in base.items():
            for v,d in pair.items():
                assert d["net"] == d["fix"]-d["harm"] == sum(d["tx"]) == sum(d["rx"].values())
                assert d["net"] == rows[k][v]["restored"]["correct"]-rows[ref][v]["restored"]["correct"]
                contrasts.append(dict(side=side,key=k,reference=ref,view=v,
                    fix=d["fix"],harm=d["harm"],changed=d["changed"],net=d["net"],
                    delta_pp=d["pp"],lower=d["ci95"][0],upper=d["ci95"][1]))

rng = np.random.default_rng(20261221)
for key in KEYS:
    ref = "PDV4" if key.startswith("PDP") else "LCF1"
    matches = [pairs[s][key][ref] for s in SIDES]
    acc = [records[s][key]["six"]["restored"]["acc"] for s in SIDES]
    difference = [x["six"]["pp"] for x in matches]
    draws = []
    for s,pair,total in zip(SIDES,matches,(201600,36000),strict=True):
        rx = np.asarray(list(pair["six"]["rx"].values()))
        assert len(rx) == (7 if s == "wisig" else 15)
        draws.append(100*rx[rng.integers(len(rx),size=(20000,len(rx)))].sum(1)/total)
    lo,hi = np.percentile(np.mean(draws,axis=0),[2.5,97.5])
    shrink = 100*(1-timings[key]["parameters"]/timings[ref]["parameters"])
    clean = [q["clean"]["pp"] for q in matches]
    summary.append(dict(key=key,reference=ref,params=timings[key]["parameters"],shrink_pct=shrink,
            wisig=acc[0],lora=acc[1],mean=sum(acc)/2,
            wisig_pp=difference[0],lora_pp=difference[1],mean_pp=sum(difference)/2,
            lower=lo,upper=hi,wisig_clean_pp=clean[0],lora_clean_pp=clean[1],
            pass_point=shrink>=20 and min(difference)>0 and min(clean)>=-.25))
save("comparison",summary)
save("scenes",detail)
save("strata",groups)
save("paired",contrasts)
save("actions",agreement)
save("costs",costs)
print("VERIFIED",len(summary),len(detail),len(groups),len(contrasts),len(agreement),len(costs))
