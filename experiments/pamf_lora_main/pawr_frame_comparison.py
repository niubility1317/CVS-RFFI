"""Collect per-packet contributions and direction ceilings in the two aligned frame studies."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDIES = (
    ("20261213-phase1-pawr-carrier-frames-lora-wisig-s2026122363-r01", "PAWR_CARRIER_FRAMES_AUDIT_20261213.json",
     {"expanded": "V17", "stationary": "V25", "tracked": "V26", "remote": "V27"}),
    ("20261214-phase1-pawr-frame-axes-lora-wisig-s2026122373-r01", "PAWR_FRAME_AXES_AUDIT_20261214.json",
     {"swapped": "V28", "diagonal": "V29", "adaptive": "V30"}),
)


def contribution(row, name, item):
    if item["net"] != item["gains"]-item["harms"] or sum(item["repeats"]) != item["net"]:
        raise ValueError("Paired gain and harm count mismatch")
    row[name+"_delta"] = item["net"]
    row[name+"_gain"] = item["gains"]
    row[name+"_loss"] = item["harms"]
    row[name+"_lo"], row[name+"_hi"] = item["interval"]
    row[name+"_draws"] = "/".join(map(str, item["repeats"]))


def records():
    previous = {}
    for run, filename, labels in STUDIES:
        research = json.loads((ROOT/"docs"/filename).read_text(encoding="utf8"))
        for side in ("wisig", "lora"):
            audit = research[side]
            info = json.loads((ROOT/"automation_reports"/"CV-SincNet"/run/f"{side}-source-u.json").read_text(encoding="utf8"))
            if (audit["side"] != side or info["side"] != side or audit["run"] != run
                    or any(audit["differences"].values()) or info["hold"] != [450]
                    or info["prior_draws"] != [18, 19, 20] or info["additional_draws"] != [27, 28, 29]
                    or info["train"] != 1800 or info["dose"] != .003 or info["steps"] != 2400
                    or info["seed"] != 2026122363):
                raise ValueError("Different treatments, budget or cohorts")
            for panel in ("prior", "redraw", "pooled"):
                data = audit["panels"][panel]
                if run == STUDIES[0][0]:
                    previous[side, panel] = data
                elif (audit["matched"] != STUDIES[0][0] or data["controls"] != previous[side, panel]["controls"]
                      or data["active"] != previous[side, panel]["active"]):
                    raise ValueError("Different reference or observation support")
                for key, version in labels.items():
                    m = data["methods"][key]
                    row = dict(side=side, panel=panel, version=version, physical=450, rows=data["rows"],
                               active=data["active"], clean=info["results"]["clean"]["methods"][key]["count"],
                               retained=m["count"])
                    for base in ("native", "pawr", "reference", "v17"):
                        row[base] = data["controls"][base]
                        contribution(row, base, m[base])
                        if row[base]+m[base]["net"] != row["retained"]:
                            raise ValueError("Wrong comparison anchor")
                    for control in ("natural", "matched", "whole"):
                        for arm, value in zip(("D", "G"), m[control], strict=True):
                            contribution(row, control+"_"+arm, value)
                    for k in ("new_both", "hurt_both"):
                        row[k] = m["credit"][k]
                    for arm in ("D", "G"):
                        for k in ("consistent", "harms", "novel"):
                            row[arm+"_"+k] = m["credit"][arm][k]
                    for k in ("rescues", "damage"):
                        for label, count in zip(("D", "G", "either", "joint"), m["credit"][k], strict=True):
                            row[k+"_"+label] = count
                    for label in ("nominal", "large"):
                        candidate = m[label]
                        if (data["methods"]["expanded"][label]["upper"] + candidate["added"]-candidate["missed"]
                                != candidate["upper"]):
                            raise ValueError("Inconsistent directional ceiling")
                        for k in ("upper", "added", "missed", "new_both", "unique_packets"):
                            row[label+"_"+k] = candidate[k]
                        row[label+"_sign_counts"] = "/".join(map(str, candidate["sign_counts"]))
                    yield row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    args = ap.parse_args()
    rows = list(records())
    if len(rows) != 42:
        raise ValueError("Incomplete method table")
    with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "paired rows verified")
