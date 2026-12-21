"""Report DCR4-relative results with a per-side 0.03% relative loss ceiling from independently scored aggregates, without truth access."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

DST = Path(__file__).resolve().parent
SRC = Path(sys.argv[1])
SIDES = ("wisig","lora")
VIEWS = ("clean","practical_high","practical_mid","practical_low_suburban",
         "practical_high_urban","practical_mid_urban","practical_low_urban","six")
SPEC = json.loads((DST/"experiment.json").read_text(encoding="utf8"))
KEYS = SPEC["aliases"]
PLAN = {r["row_id"]:r["data_overrides"] for r in SPEC["rows"]}
with (DST/"matrix_costs.csv").open(encoding="utf8",newline="") as f:
    OPS = {(x["side"],x["key"]):x for x in csv.DictReader(f)}
GOLD = {"wisig":159261,"lora":28422}


def read(name):
    return json.loads((SRC/(name+".json")).read_text(encoding="utf8"))


def save(name,rows):
    if not rows:
        return
    with (DST/(name+".csv")).open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


metric,pairs = {},{}
scenes,strata,changes,held,histories,costs,table = [],[],[],[],[],[],[]
for side,n in zip(SIDES,(33600,6000),strict=True):
    rows = metric[side] = {"SFX5":read(side+"/SFX5/metrics")["summary"]}
    base = rows["SFX5"]
    assert base["six"]["restored"]["correct"]==GOLD[side]
    pair = pairs[side] = read(side+"/contrasts")
    for k in KEYS:
        folder=side+"/"+k+"/"
        frozen=read(folder+"frozen")
        score=read(folder+"metrics")
        end=read(folder+"complete")
        plan=PLAN[side+"-"+k]
        assert frozen["side"]==end["side"]==score["side"]==side
        assert frozen["key"]==end["arm"]==score["arm"]==k
        assert all(not frozen[z] for z in ("f_updated","U_label_reads","target_reads"))
        assert frozen["steps"]==plan["steps"] and frozen["parameters"]==plan["g_params"]
        assert frozen["parent"]==plan["parent"] and end["truth_read"] is False
        assert end["views"]==list(VIEWS[:7]) and end["panel"]==plan["panel"]
        rows[k]=score["summary"]
        for ep,vals in enumerate(frozen["history"],1):
            histories.extend(dict(side=side,key=k,predictor=ep,item=name,value=val)
                             for name,val in zip(frozen["names"],vals,strict=True))
        timing=read(folder+"cost")
        t=timing["measurements"]
        assert t[k]["parameters"]==frozen["parameters"] and t["SFX5"]["parameters"]==14104000
        assert int(OPS[side,k]["raw_module_MACs"])==t[k]["module_MACs"]
        assert frozen["plan"]==plan["new_widths"] and frozen["tc"]==plan["remaining_tc_params"]
        assert frozen["heads"]==plan["remaining_direction_params"] and frozen["edit"]==645184
        for tag in ("SFX5",k):
            item=t[tag]
            assert item["n"]==32
            costs.append(dict(side=side,row=k,method=tag,params=item["parameters"],
                state_bytes=frozen["state_bytes"] if tag==k else item["state_bytes"],named_state_bytes=item["state_bytes"],file_bytes=read(side+"/"+tag+"/frozen")["file_bytes"],
                module_MACs=int(OPS[side,k]["adjusted_MACs"]) if tag==k else item["module_MACs"],g_p50=item["g_ms"][0],g_p95=item["g_ms"][1],
                gf_p50=item["gf_ms"][0],gf_p95=item["gf_ms"][1],gpu=timing["gpu"],
                timing_vs_SFX5_pct=100*(1-item["g_ms"][0]/t["SFX5"]["g_ms"][0])))
        diag=read(folder+"held")
        assert set(diag)==set(VIEWS[1:7])
        for v,d in diag.items():
            assert d["n"]==300 and d["matches"]<=300
            held.append(dict(side=side,key=k,view=v,**d))
        for view,axes in score["details"].items():
            for axis,sub in axes.items():
                assert sum(a["restored"]["n"] for a in sub.values())==rows[k][view]["restored"]["n"]
                for label,items in sub.items():
                    z=items["restored"]
                    strata.append(dict(side=side,key=k,view=view,axis=axis,group=label,
                                 n=z["n"],correct=z["correct"],acc=z["acc"],raw=items["raw"]["acc"],
                                 macro_f1=z.get("macro_f1"),fix=z["fix"],harm=z["harm"]))
    for k,summary in rows.items():
        assert sum(summary[v]["restored"]["correct"] for v in VIEWS[1:7])==summary["six"]["restored"]["correct"]
        for v in VIEWS:
            val,raw=summary[v]["restored"],summary[v]["raw"]
            d=pair[k]["SFX5"][v] if k!="SFX5" else {}
            assert val["n"]==n*(6 if v=="six" else 1)
            assert raw["correct"]==base[v]["raw"]["correct"]
            assert val["correct"]-raw["correct"]==val["fix"]-val["harm"]
            scenes.append(dict(side=side,key=k,view=v,correct=val["correct"],n=val["n"],acc=val["acc"],
                     macro_f1=val["macro_f1"],raw=raw["acc"],fix=d.get("fix"),harm=d.get("harm"),
                     net_vs_SFX5=d.get("net"),changed_vs_SFX5=d.get("changed"),delta_vs_SFX5_pp=d.get("pp")))
    for k,other in pair.items():
        for ref,views in other.items():
            for v,d in views.items():
                assert d["net"]==d["fix"]-d["harm"]==sum(d["tx"])==sum(d["rx"].values())
                assert d["net"]==rows[k][v]["restored"]["correct"]-rows[ref][v]["restored"]["correct"]
                changes.append(dict(side=side,key=k,reference=ref,view=v,fix=d["fix"],harm=d["harm"],
                      net=d["net"],changed=d["changed"],delta_pp=d["pp"],lower=d["ci95"][0],upper=d["ci95"][1]))

for k in KEYS:
    params=[c["params"] for c in costs if c["method"]==k]
    assert len(params)==2 and len(set(params))==1
    rec=dict(key=k,params=params[0],saving_vs_DCR4_pct=100*(1-params[0]/13814787))
    for side in SIDES:
        w=metric[side][k]
        p=pairs[side][k]["SFX5"]
        base=GOLD[side]
        net=p["six"]["net"]
        anchor=read(side+"/DCR4/metrics")["summary"]
        count=w["six"]["restored"]["correct"]
        drift=count-anchor["six"]["restored"]["correct"]
        assert anchor["six"]["restored"]["correct"]=={"wisig":159271,"lora":28421}[side]
        for col,val in dict(net_vs_DCR4=drift,pp_vs_DCR4=100*drift/w["six"]["restored"]["n"],
                            clean_net_vs_DCR4=w["clean"]["restored"]["correct"]-anchor["clean"]["restored"]["correct"],
                            correct=w["six"]["restored"]["correct"],acc=w["six"]["restored"]["acc"],
                            net_vs_SFX5=net,pp_vs_SFX5=p["six"]["pp"],relative_vs_SFX5_pct=100*net/base,
                            clean_net_vs_SFX5=p["clean"]["net"],clean_pp_vs_SFX5=p["clean"]["pp"],
                            sfx5_tolerance=(10000*net>=-base),floor=count-drift-3*(count-drift)//10000,
                            eligible=(10000*drift>=-3*(count-drift))).items():
            rec[side+"_"+col]=val
    rec["joint"]=rec["wisig_eligible"] and rec["lora_eligible"]
    rec["worst_relative_pct"]=min(100*rec[s+"_net_vs_DCR4"]/a for s,a in zip(SIDES,(159271,28421)))
    rec["old_tolerance"]=all(rec[s+"_sfx5_tolerance"] for s in SIDES)
    table.append(rec)

passing=[t for t in table if t["joint"]]
choice=min(passing,key=lambda t:(t["params"],-t["worst_relative_pct"],int(t["key"][3:]))) if passing else None
for name,values in (("comparison",table),("scenes",scenes),("paired",changes),
                    ("held",held),("strata",strata),("training",histories),("costs",costs)):
    save(name,values)
    print(name,len(values))
result={"eligible":[t["key"] for t in passing],"choice":choice,"SFX5_counts":GOLD,
        "DCR4_counts":{"wisig":159271,"lora":28421},"parent":"RCA5"}
(DST/"selection.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
print(result)
