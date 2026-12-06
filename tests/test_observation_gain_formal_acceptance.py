import copy
import pytest
from experiments.cric_dura_comparison.evaluation import VIEWS
from experiments.pamf_lora_main.observation_gain_formal_acceptance import assess, SOURCE


def fixture():
    limits = dict(clean_noninferiority_pp=.25, six_view_noninferiority_pp=.25,
                  low_urban_noninferiority_pp=.5, single_view_max_drop_pp=1.,
                  receiver_or_tx_max_drop_pp=2., subgroup_min_packets=100)
    def reading(value):
        result = {v: {"accuracy_percent": value, "correct": int(value), "count": 100} for v in VIEWS}
        result["six_scene_accuracy_percent"] = value
        return result
    controls = {"real_gain": reading(90.), "fusion": reading(90.)}
    paired = {v: {"repaired": 0, "harmed": 0, "net": 0} for v in (*VIEWS, "six_scene")}
    ci = {v: [-.1, .1] for v in (*VIEWS, "six_scene")}
    overall = {"count": 100, "readouts": controls, "paired": {"real_gain": paired},
               "paired_ci95_pp": {"real_gain": ci}}
    group = {"count": 100, "readouts": copy.deepcopy(controls)}
    summary = {"overall": overall, "by_receiver": {"rx": group}, "by_transmitter": {}}
    return {"status":"ANALYZED", "truth_last":True, "dataset":"lora", "candidate":SOURCE,
            "results":{"all_registered":summary}}, limits


def test_acceptance_separates_noninferiority_and_strict_superiority():
    score, limits = fixture()
    out = assess(score, limits)
    assert out["meets_noninferiority"]
    assert not out["views"]["clean"]["strictly_superior"]
    score["results"]["all_registered"]["overall"]["readouts"]["fusion"]["clean"]["accuracy_percent"] = 89.5
    assert not assess(score, limits)["meets_noninferiority"]


def test_receiver_and_transmitter_group_limits_are_enforced():
    score, limits = fixture()
    score["results"]["all_registered"]["by_receiver"]["rx"]["readouts"]["fusion"]["practical_mid"]["accuracy_percent"] = 87.
    out = assess(score, limits)
    assert not out["meets_noninferiority"]
    assert out["subgroup_failures"][0]["view"] == "practical_mid"
    score["truth_last"] = False
    with pytest.raises(ValueError, match="independently scored"):
        assess(score, limits)
