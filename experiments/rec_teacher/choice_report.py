"""Distinguish the one guiding readout from the two readers never used to fit these gates."""
import sys
import json
from pathlib import Path
from statistics import mean
from report import table, VIEWS
from parent_changes import analyze


def breakdown(data,side,folder):
    guide=2026092701 if side=="wisig" else 2026092702
    transfer=[]
    actions=[]
    diagnostics=[]
    for arm,r in data.items():
        assert r["scored"]["side"]==r["validation"]["side"]==side
        for pop in r["scored"]["metrics"]:
            for tag,used in (("guide",True),("held",False)):
                pairs=[v for v in r["paired"] if v["pop"]==pop and (int(v["seed"])==guide)==used]
                for view in ("six",*VIEWS):
                    rows=[v for v in pairs if (v["view"]!="clean" if view=="six" else v["view"]==view)]
                    assert len(rows)==(6 if view=="six" else 1)*(1 if used else 2)
                    def avg(col):
                        return mean(float(v[col]) for v in rows)
                    transfer.append(dict(arm=arm,pop=pop,reader_group=tag,view=view,
                         seeds=" ".join(sorted(set(str(v["seed"]) for v in rows))),
                         raw=avg("raw"),parent=avg("matched"),acc=avg("acc"),gain_pp=avg("acc")-avg("matched"),
                         fixes=sum(int(v["matched_fix"]) for v in rows),harms=sum(int(v["matched_harm"]) for v in rows)))
        for view,v in r["validation"]["views"].items():
            if v.get("consensus") or v.get("periodic") or v.get("blend"):
                continue
            if v.get("modal"):
                own,swap,wrong,zero=v["swap"]
                diagnostics.append(dict(arm=arm,view=view,n=v["n"],available=v["available"],
                    parent_fix=v["parent_fix"],parent_harm=v["parent_harm"],
                    tx_probe=v["tx_probe"],rx_probe=v["rx_probe"],code_variance=v["condition_var"],
                    v5_self=own,v5_swap=swap,v5_wrong=wrong,v5_zero=zero))
                continue
            for name,counts,n in (("source_V",v["actions"],v["n"]),
                                  ("test_all",r["predicted"]["actions"][view],168000 if side=="wisig" else 30000)):
                labels=("PGT2","raw","half","real","PEER") if v.get("stacked") else ("PGT2","raw","TC1","unit","ALL")
                if v.get("crossfit"):
                    labels=("PGT2","raw","half","real","full","extend","TC1","CG","repeat")
                if v.get("physical"):
                    labels=(*labels,"CG","CG_REAL","REPEAT","AGREE")
                if v.get("committee"):
                    labels=(*labels,"mix","shrink")
                assert len(counts)==len(labels) and sum(counts)==n
                actions.append(dict(arm=arm,pop=name,view=view,n=n,
                    **dict(zip(labels,counts)),
                    source_available=v["available"] if name=="source_V" else "",
                    source_fixes=v["parent_fix"] if name=="source_V" else "",
                    source_harms=v["parent_harm"] if name=="source_V" else ""))
    table(folder/"reader_transfer.csv",transfer)
    if actions:
        table(folder/"actions.csv",actions)
    if diagnostics:
        table(folder/"modal_diagnostics.csv",diagnostics)


if __name__=="__main__":
    root,run,side=sys.argv[1:]
    base=Path(root)/"automation_reports/CV-SincNet"
    dest=base/run/side
    data=json.loads((Path(root)/"local_artifacts"/run/(side+"-summary.json")).read_text(encoding="utf8"))
    breakdown(data,side,dest)
    analyze(base,side,dest)
