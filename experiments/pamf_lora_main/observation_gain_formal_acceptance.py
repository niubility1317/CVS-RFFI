"""Apply preregistered single-seed noninferiority limits to frozen formal scores."""

import argparse
from pathlib import Path

from experiments.cric_dura_comparison.io import read, write
from experiments.cric_dura_comparison.evaluation import VIEWS

SOURCE = "20261206-phase1-spectral-capacity-lora-wisig-s2026120541-r65"
CANDIDATE = "fusion"
CONTROLS = {"lora": "real_gain", "wisig": "dura_v1"}


def assess(score, limits, *, source=SOURCE, seed=2026120541):
    dataset = score.get("dataset")
    if (dataset not in CONTROLS or score.get("status") != "ANALYZED" or
            score.get("truth_last") is not True or score.get("candidate") != source):
        raise ValueError("Expected the independently scored frozen R65 formal matrix")
    control = CONTROLS[dataset]
    summary = score["results"]["all_registered"]
    overall = summary["overall"]
    if CANDIDATE not in overall["readouts"] or control not in overall["readouts"]:
        raise ValueError("Expected the registered same-side candidate and strong control")
    candidate, baseline = (overall["readouts"][key] for key in (CANDIDATE, control))
    rows = {}
    for view in VIEWS:
        diff = candidate[view]["accuracy_percent"] - baseline[view]["accuracy_percent"]
        bound = (limits["clean_noninferiority_pp"] if view == "clean" else
                 limits["low_urban_noninferiority_pp"] if view == "practical_low_urban" else
                 limits["single_view_max_drop_pp"])
        ci = overall["paired_ci95_pp"][control][view]
        rows[view] = dict(candidate=candidate[view], control=baseline[view], difference_pp=diff,
                          maximum_drop_pp=bound, meets=diff >= -bound,
                          paired=overall["paired"][control][view], ci95_pp=ci, strictly_superior=ci[0] > 0.)
    diff = candidate["six_scene_accuracy_percent"] - baseline["six_scene_accuracy_percent"]
    ci = overall["paired_ci95_pp"][control]["six_scene"]
    rows["six_scene"] = dict(candidate=candidate["six_scene_accuracy_percent"],
                             control=baseline["six_scene_accuracy_percent"], difference_pp=diff,
                             maximum_drop_pp=limits["six_view_noninferiority_pp"],
                             meets=diff >= -limits["six_view_noninferiority_pp"],
                             paired=overall["paired"][control]["six_scene"], ci95_pp=ci,
                             strictly_superior=ci[0] > 0.)
    failures = []
    for kind in ("by_receiver", "by_transmitter"):
        for group, result in summary[kind].items():
            if result["count"] < limits["subgroup_min_packets"]:
                continue
            for view in VIEWS:
                a = result["readouts"][CANDIDATE][view]["accuracy_percent"]
                b = result["readouts"][control][view]["accuracy_percent"]
                if a - b < -limits["receiver_or_tx_max_drop_pp"]:
                    failures.append(dict(kind=kind, group=group, count=result["count"], view=view,
                                         difference_pp=a-b))
    return dict(dataset=dataset, seed=seed, candidate=CANDIDATE, strong_control=control,
                noninferiority_uses="point estimates", strict_superiority_uses="paired 95% lower bound > 0",
                views=rows, subgroup_failures=failures,
                meets_noninferiority=all(row["meets"] for row in rows.values()) and not failures,
                previously_exposed_fixed_benchmark=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, assess(read(args.scores), read(args.recipe)["formal"]))
