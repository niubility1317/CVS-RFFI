"""Export both fixed-dose studies from the archived counts and paired Boolean audits."""
import argparse
import csv
import json
from pathlib import Path

from . import pawr_shape_comparison as c


RUNS = {2333: ("20261213-phase1-pawr-branch-bending-lora-wisig-s2026122333-r02", "BRANCH_BENDING"),
        2343: ("20261213-phase1-pawr-factorial-risk-lora-wisig-s2026122343-r01", "FACTORIAL_RISK")}
VERSIONS = {"expanded": 17, "individual": 19, "protected": 20, "paired": 21,
            "independent": 22, "factorial": 23, "guarded": 24}


def records(root=c.ROOT):
    parent = {}
    for run, (name, short) in RUNS.items():
        audit = json.loads((root.parents[1]/"docs"/f"PAWR_{short}_AUDIT_20261213.json").read_text(encoding="utf8"))
        for side in c.SIDES:
            raw = json.loads((root/name/f"{side}-source-u.json").read_text(encoding="utf8"))
            cross = audit[side]["cross"]
            if (raw["side"] != side or raw["seed"] != 2026120000+run or raw["hold"] != [450]
                    or raw["additional_draws"] != [21, 22, 23] or raw["dose"] != .003 or cross["run"] != name
                    or (run == 2343 and cross.get("aligned") != RUNS[2333][0])):
                raise ValueError("Changed source conditions or absent V17 alignment")
            groups = [raw["panels"][0]["results"]]
            for key in raw["methods"]:
                values = c.summary(groups, key)
                for panel in c.PANELS:
                    data = values[panel]
                    hit = data["variants"]["full"]
                    credit = cross["panels"][panel][key]
                    if key == "expanded":
                        if run == 2333:
                            parent[side, panel] = hit["count"]
                        else:
                            if parent[side, panel] != hit["count"]:
                                raise ValueError("Mismatched V17 counts")
                            continue
                    diff = credit["versus_v17"]["full"]
                    if (diff["delta"] != hit["count"]-parent[side, panel] or hit["count"] != credit["count"]
                            or diff["repaired"] + diff["newly_rescued"] != diff["gain"]
                            or diff["newly_harmed"] + diff["lost_rescue"] != diff["loss"]
                            or sum(credit["harms"]) != credit["shared"]["loss"]
                            or data["active"] != raw["direction"][panel][key]["active"]):
                        raise ValueError("Counterfactual decomposition mismatch")
                    row = dict(run=run, side=side, panel=panel, method=f"V{VERSIONS[key]}",
                               physical=450, observations=data["rows"], active=data["active"],
                               anchor_d=data["usage"][0], anchor_g=data["usage"][1],
                               clean=values["clean"]["variants"]["full"]["count"],
                               count=hit["count"], reference=data["variants"]["reference"]["count"],
                               v17=parent[side, panel])
                    for base in ("native", "pawr"):
                        row[base] = data["controls"][base]
                        change = hit[base]
                        for k in ("gain", "loss", "delta"):
                            row[f"{base}_{k}"] = change[k]
                        for k in (1, 2, 3):
                            row[f"{base}_{k}"] = values[f"{panel}_{k}"]["variants"]["full"][base]["delta"]
                        low, high = audit[side]["repeat"]["methods"][key][base][panel]["interval"]
                        row[f"{base}_low"], row[f"{base}_high"] = low, high
                    for family in c.ARMS:
                        for arm, outcome in zip(("d", "g"), data[family], strict=True):
                            row[f"{family}_{arm}"] = outcome["delta"]
                    for field in ("delta", "gain", "loss", "repaired", "newly_rescued", "newly_harmed", "lost_rescue"):
                        row["v17_"+field] = diff[field]
                    for field in ("rescues", "harms"):
                        for tag, n in zip(("d", "g", "either", "joint"), credit[field], strict=True):
                            row[f"{field}_{tag}"] = n
                    for tag in ("d", "g"):
                        row[f"{tag}_consistent"] = credit[tag]["all_four"]
                        row[f"{tag}_novel"] = credit[tag]["novel"]
                    row.update(new_both=credit["new_both"], harm_both=credit["harm_both"])
                    yield row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    args = ap.parse_args()
    rows = list(records())
    if len(rows) != 28:
        raise ValueError("Missing method or condition")
    with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows cross-checked")
