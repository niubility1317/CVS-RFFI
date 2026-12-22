"""Reconstruct six-view paired accuracy rankings from independently frozen scores."""
import csv
import json
import sys
from fractions import Fraction
from pathlib import Path

DST = Path(__file__).resolve().parent
SRC = Path(sys.argv[1])
SIDES = ("wisig","lora")
BASE = dict(wisig=158926,lora=28279)
N = dict(wisig=33600,lora=6000)
VIEWS = ("clean","practical_high","practical_mid","practical_low_suburban",
         "practical_high_urban","practical_mid_urban","practical_low_urban","six")
SPEC = json.loads((DST/"experiment.json").read_text(encoding="utf8"))
PLAN = {r["row_id"]:r["data_overrides"] for r in SPEC["rows"]}


def read(path):
    return json.loads((SRC/path).read_text(encoding="utf8"))


def save(name,rows):
    with (DST/name).open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


scenes,details,history,costs,comparisons,training = [],[],[],[],[],[]
for key in SPEC["aliases"]:
    pair = {}
    for s in SIDES:
        base = read(f"{s}/BAG42/metrics.json")["summary"]
        assert base["six"]["restored"]["correct"]==BASE[s]
        d = Path(s)/key
        fr,score,end,paired,cost = [read(d/(name+".json")) for name in ("frozen","metrics","complete","paired","cost")]
        plan = PLAN[s+"-"+key]
        assert fr["side"]==score["side"]==end["side"]==s and fr["key"]==score["arm"]==end["arm"]==key
        assert fr["steps"]==4800 and fr["new_steps"]==0 and fr["calibration_count"]==62400
        assert fr["parent"]==plan["parent"] and fr["parent_key"]==plan["teacher_key"]
        assert fr["cumulative_steps"]==plan["cumulative_steps"]
        assert fr["parameters"]==559019 and fr["real_scalars"]==plan["full_real_scalars"]
        assert fr["trainable"]==plan["trainable_at_fit"] and fr["recipe"]==[plan["source_model"],*plan["loss_plan"][1:]]
        assert fr["style"]==plan["loss_plan"][0] and not any(fr[t] for t in ["target_reads","U_label_reads","f_updated"])
        assert end["truth_read"] is False and end["views"]==list(VIEWS[:7]) and end["panel"]==plan["panel"]
        center,alpha,beta,right,mix = fr["recipe"]
        assert fr["source_export"]==plan["source_export"] and fr["recipe_origin"]==[fr["center"],1.,1.4,.5]
        fields = dict(key=key,teacher=fr["parent_key"],center=center,style=fr["style"],
                      tc_gain=alpha,edit_gain=beta,late_gain=right,mix=mix,parameters=fr["parameters"],
                      stages={"LCF1":1,"SFX5":3,"RCA5":4}[fr["parent_key"]],steps=fr["cumulative_steps"])
        if pair:
            assert all(pair[k]==v for k,v in fields.items())
        else:
            pair.update(fields)
        summary = score["summary"]
        for mode in ("raw","restored"):
            assert sum(summary[v][mode]["correct"] for v in VIEWS[1:7])==summary["six"][mode]["correct"]
        for v in VIEWS:
            r,raw,ref,p = summary[v]["restored"],summary[v]["raw"],base[v]["restored"],paired[v]
            assert r["n"]==N[s]*(6 if v=="six" else 1) and raw["correct"]==base[v]["raw"]["correct"]
            assert r["correct"]-ref["correct"]==p["net"]==p["fix"]-p["harm"]==sum(p["tx"])==sum(p["rx"].values())
            scenes.append(dict(side=s,key=key,view=v,n=r["n"],correct=r["correct"],acc=r["acc"],
                               raw=raw["acc"],macro_f1=r["macro_f1"],bag42=ref["acc"],net=p["net"],pp=p["pp"],
                               fix=p["fix"],harm=p["harm"],changed=p["changed"],lo=p["ci95"][0],hi=p["ci95"][1]))
            if v in ("six","clean"):
                pre = s+"_"+("clean_" if v=="clean" else "")
                pair.update({pre+t:a for t,a in dict(correct=r["correct"],acc=r["acc"],net=p["net"],
                                                     pp=p["pp"],fix=p["fix"],harm=p["harm"]).items()})
            for axis,groups in score["details"][v].items():
                assert sum(entry["restored"]["n"] for entry in groups.values())==r["n"]
                refgroups = read(f"{s}/BAG42/metrics.json")["details"][v][axis]
                for label,entry in groups.items():
                    val = entry["restored"]
                    old = refgroups[label]["restored"]
                    assert val["n"]==old["n"]
                    details.append(dict(side=s,key=key,view=v,axis=axis,group=label,n=val["n"],
                                        correct=val["correct"],acc=val["acc"],net=val["correct"]-old["correct"],
                                        pp=val["acc"]-old["acc"],macro_f1=val.get("macro_f1")))
        t = cost["measurements"]
        for tag in ("BAG42",key):
            a = t[tag]
            assert a["parameters"]==559019 and a["n"]==32
            costs.append(dict(side=s,key=key,model=tag,params=a["parameters"],module_MACs=a["module_MACs"],
                              state_bytes=a["state_bytes"],file_bytes=read(f"{s}/{tag}/frozen.json")["file_bytes"],
                              g_ms=a["g_ms"][0],g_p95=a["g_ms"][1],gf_ms=a["gf_ms"][0],gf_p95=a["gf_ms"][1],
                              gpu=cost["gpu"]))
        if int(key[3:])%32==0:
            training.append(dict(side=s,center=center,teacher=fr["parent_key"],style=fr["style"],
                                 seconds=fr["original_fit_seconds"],calibration_seconds=fr["calibration_seconds"],
                                 steps=fr["steps"],peak_MiB=fr["peak_MiB"]))
            for j,values in enumerate(fr["history"],1):
                history.append(dict(side=s,center=center,step=1200*j,**dict(zip(fr["names"],values,strict=True))))
    pair["mean_acc"] = (pair["wisig_acc"]+pair["lora_acc"])/2
    pair["weaker_retained_pct"] = 100*min(pair[s+"_correct"]/BASE[s] for s in SIDES)
    pair["strict"] = all(pair[s+"_net"]>0 for s in SIDES)
    pair["nondecreasing"] = all(pair[s+"_net"]>=0 for s in SIDES)
    comparisons.append(pair)


def balance(x):
    return (-min(Fraction(x[s+"_correct"],BASE[s]) for s in SIDES),
            -sum(Fraction(x[s+"_correct"],N[s]) for s in SIDES),int(x["key"][3:]))


def rank(x):
    return (x["steps"],*balance(x))


assert len(comparisons)==96 and len(training)==6
wins = sorted([c for c in comparisons if c["strict"]],key=rank)
stable = sorted([c for c in comparisons if c["nondecreasing"]],key=rank)
best = min(comparisons,key=balance)
selection = dict(reference=BASE,winner=wins[0]["key"] if wins else None,
                 strict=[x["key"] for x in wins],nondecreasing=[x["key"] for x in stable],
                 strongest_balance=best["key"],per_teacher={})
for t in ("LCF1","SFX5","RCA5"):
    subset = [c for c in comparisons if c["teacher"]==t]
    assert len(subset)==32
    selection["per_teacher"][t] = dict(best=min(subset,key=balance)["key"],
        strict=sum(c["strict"] for c in subset),stable=sum(c["nondecreasing"] for c in subset))
save("scenes.csv",scenes)
save("strata.csv",details)
save("training.csv",training)
save("history.csv",history)
save("costs.csv",costs)
save("comparison.csv",sorted(comparisons,key=lambda x:(not x["strict"],x["steps"] if x["strict"] else 0,*balance(x))))
(DST/"test_selection.json").write_text(json.dumps(selection,indent=2)+"\n",encoding="utf8")
print(selection)
