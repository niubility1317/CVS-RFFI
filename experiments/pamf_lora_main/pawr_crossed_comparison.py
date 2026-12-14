"""Export all 16 arm pairs, including zero and negative contributions."""
import argparse
import csv
import json
from pathlib import Path

from .pawr_frame_comparison import ROOT, contribution


RUN = "20261214-phase1-pawr-crossed-frames-lora-wisig-s2026122383-r01"


def records():
    audit = json.loads((ROOT/"docs"/"PAWR_CROSSED_FRAMES_AUDIT_20261214.json").read_text(encoding="utf8"))
    for side in ("wisig", "lora"):
        info = json.loads((ROOT/"automation_reports"/"CV-SincNet"/RUN/f"{side}-source-u.json").read_text(encoding="utf8"))
        study = audit[side]
        if (study["side"] != side or study["run"] != RUN or any(study["differences"].values())
                or info["side"] != side or info["train"] != 0 or info["prior_draws"] != [18, 19, 20]
                or info["additional_draws"] != [30, 31, 32]):
            raise ValueError("Different paired replay")
        for panel in ("prior", "redraw", "pooled"):
            table = study["panels"][panel]
            methods = table["rows_by_pair"]
            views = ("prior", "redraw") if panel == "pooled" else (panel,)
            raw = [info["results"][key] for key in views]
            for key, data in methods.items():
                d, g = key.split("_")
                row = dict(side=side, panel=panel, pair=key, d=d, g=g, physical=450, rows=table["rows"],
                           active=sum(x["active"] for x in raw), retained=data["count"],
                           clean=info["results"]["clean"]["methods"][key]["count"])
                if sum(x["methods"][key]["count"] for x in raw) != data["count"]:
                    raise ValueError("Changed pair")
                for k in ("native", "pawr", "reference", "v17"):
                    contribution(row, k, data[k])
                    row[k] = table["controls"][k]
                    if row[k]+row[k+"_delta"] != row["retained"]:
                        raise ValueError("Different baseline")
                for a, single in zip("DG", ["D17_"+g, d+"_G17"], strict=True):
                    arm = data[a]
                    for k, effect in zip(("natural", "matched", "whole"), arm["effects"], strict=True):
                        contribution(row, k+"_"+a, effect)
                    contribution(row, "upgrade_"+a, arm["change"])
                    if row["upgrade_"+a+"_delta"] + methods[single]["count"] != data["count"]:
                        raise ValueError("Wrong arm replaced")
                    row[a+"_novel"] = arm["novel"]
                    row[a+"_consistent"] = arm["gains"]
                    row[a+"_harms"] = arm["harms"]
                for name in ("new_both", "harm_both", "unique", "interaction", "only_joint_upgrade",
                             "only_joint_loss", "gain_both_baselines_every_draw", "positive_contributions"):
                    row[name] = data[name]
                yield row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    args = ap.parse_args()
    rows = list(records())
    if len(rows) != 96:
        raise ValueError("Incomplete pair or cohort")
    with args.csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows cross-checked")
