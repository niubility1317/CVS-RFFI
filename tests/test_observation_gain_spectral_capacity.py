import json
from pathlib import Path

from experiments.pamf_lora_main.observation_gain_clean_source import (
    LARGE_SCHEDULE_RUN, SPECTRAL_CAPACITY_RUN, TRIALS, recipe_for,
)


def test_spectral_capacity_variants_preserve_matched_training_recipe():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    baseline = recipe_for(recipe, TRIALS[LARGE_SCHEDULE_RUN]["steps1280"])
    widths = []
    for trial in TRIALS[SPECTRAL_CAPACITY_RUN].values():
        result = recipe_for(recipe, trial)
        widths.append(result["model"]["spectral_width"])
        assert {k: v for k, v in result["model"].items() if k != "spectral_width"} == {
            k: v for k, v in baseline["model"].items() if k != "spectral_width"}
        assert result["optimizer"] == baseline["optimizer"]
        assert result["loss"] == baseline["loss"]
        assert result["sampling"] == baseline["sampling"]
        assert "spectral_width" not in result["loss"]
    assert widths == [20, 28]
