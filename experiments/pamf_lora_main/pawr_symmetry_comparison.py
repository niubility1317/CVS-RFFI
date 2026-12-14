"""Recompute 72 version-by-panel rows. Only the first (18-20) panel is shared by all runs."""
from pathlib import Path
import csv
import json


ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    ("SUBSPACE", "20261214-phase1-pawr-branch-subspace-lora-wisig-s2026122413-r01", 36, ("response", "detail", "projection", "extended")),
    ("TANGENT", "20261214-phase1-pawr-local-tangents-lora-wisig-s2026122423-r01", 39, ("transport", "innovation", "joint", "stable")),
    ("SYMMETRY", "20261214-phase1-pawr-symmetry-lora-wisig-s2026122433-r01", 42, ("delay", "carrier", "field", "protected"))
)


def add_pair(row, key, comparison):
    net = comparison["net"]
    if net != comparison["gains"]-comparison["harms"] or sum(comparison["repeats"]) != net:
        raise ValueError("Unbalanced changes")
    for tag in ("net", "gains", "harms"):
        row[f"{key}_{tag}"] = comparison[tag]
    row[key+"_lo"], row[key+"_hi"] = comparison["interval"]
    row[key+"_draws"] = " ".join(str(k) for k in comparison["repeats"])


def records():
    common = {}
    for study, (name, run, start, methods) in enumerate(SOURCES):
        audit = json.loads((ROOT/"docs"/f"PAWR_{name}_AUDIT_20261214.json").read_text(encoding="utf8"))
        for side in ("wisig", "lora"):
            info = json.loads((ROOT/"automation_reports"/"CV-SincNet"/run/f"{side}-source-u.json").read_text(encoding="utf8"))
            group = audit[side]
            if (info["side"] != side or group["side"] != side or group["run"] != run or any(group["checks"].values())
                    or info["prior_draws"] != [18, 19, 20] or info["additional_draws"] != list(range(start, start+3))
                    or info["hold"] != [450] or info["dose"] != .003 or tuple(info["methods"]) != methods):
                raise ValueError("Different data or intervention contract")
            for label, panel in group["panels"].items():
                if label not in ("prior", "redraw", "pooled"):
                    raise ValueError("Unexpected panel")
                keys = ("native", "pawr", "v17", "ref", "dura", "gain", "raw")
                controls = {k: panel["controls"][k] for k in keys}
                if label == "prior":
                    if controls != common.setdefault(side, controls):
                        raise ValueError("Mismatched common historical controls")
                for j, method in enumerate(methods):
                    x = panel["methods"][method]
                    clean = info["results"]["clean"]["methods"][method]["count"]
                    row = dict(side=side, version=f"V{37+4*study+j}", study=name, method=method, panel=label,
                               extra_draw=start, packets=450, observations=panel["rows"], active=panel["active"],
                               clean=clean, count=x["count"], **controls)
                    row["refs_d"], row["refs_g"] = panel["references_active"]
                    if row["refs_d"]+row["refs_g"] != row["active"]:
                        raise ValueError("Reference participation changed")
                    for key in ("native", "pawr", "v17", "ref"):
                        if x[key]["net"] != x["count"]-controls[key]:
                            raise ValueError("Unpaired baseline")
                        add_pair(row, key, x[key])
                    for family in ("natural", "matched", "whole"):
                        for arm, result in zip(("D", "G"), x[family], strict=True):
                            add_pair(row, family+"_"+arm, result)
                    row["recovered_both"] = x["credit"]["new_both"]
                    row["lost_both"] = x["credit"]["hurt_both"]
                    for k in ("rescues", "damage"):
                        for part, value in zip(("D", "G", "either", "joint"), x["credit"][k], strict=True):
                            row[f"{k}_{part}"] = value
                    row["endpoint_d"], row["endpoint_g"] = (x["independent"][k]["count"] for k in ("dura", "gain"))
                    if (x["count"]-row["endpoint_d"] != row["whole_G_net"]
                            or x["count"]-row["endpoint_g"] != row["whole_D_net"]):
                        raise ValueError("Incorrect endpoint order")
                    yield row


if __name__ == "__main__":
    rows = list(records())
    if len(rows) != 72 or len({(x["side"], x["version"], x["panel"]) for x in rows}) != 72:
        raise ValueError("Missing version")
    dest = ROOT/"docs"/"PAWR_BRANCH_COMPARISON_20261214.csv"
    with dest.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "paired comparisons written")
