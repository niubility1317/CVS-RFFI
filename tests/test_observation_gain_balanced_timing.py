import json
from pathlib import Path

from experiments.pamf_lora_main.observation_gain_clean_source import (
    LARGE_SCHEDULE_RUN, TIMING_SCALE_RUN, TRIALS, recipe_for,
)


def test_balanced_timing_variants_change_only_full_timing_loss_weight():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    baseline = recipe_for(recipe, TRIALS[LARGE_SCHEDULE_RUN]["steps1280"])
    weights = []
    for trial in TRIALS[TIMING_SCALE_RUN].values():
        candidate = recipe_for(recipe, trial)
        weights.append(candidate["loss"]["timing"])
        assert candidate["model"] == baseline["model"]
        assert candidate["optimizer"] == baseline["optimizer"]
        assert candidate["sampling"] == baseline["sampling"]
        assert {k: v for k, v in candidate["loss"].items() if k != "timing"} == {
            k: v for k, v in baseline["loss"].items() if k != "timing"}
        assert candidate["loss"].get("timing_positive_weight", 1.) == 1.
    assert weights == [2., 4.]
