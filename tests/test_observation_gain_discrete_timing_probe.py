import json
from pathlib import Path
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import recipe_for, TRIALS, TIMING_GRADIENT_RUN
from experiments.pamf_lora_main.observation_gain_discrete_timing_probe import hard_timing_output


def test_hard_timing_is_common_native_length_and_hook_is_removed():
    torch.set_num_threads(2)
    cfg = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    model = ObservationGainRestorer(recipe_for(cfg, TRIALS[TIMING_GRADIENT_RUN]["project_conflict"])["model"]).eval()
    with torch.no_grad():
        model.timing.net[-1].bias.fill_(0.)
        for length in (256, 8192):
            x = torch.randn(2, length, dtype=torch.complex64)
            baseline = model(x)
            hard = hard_timing_output(model, x, .5)
            assert hard.shape == x.shape and hard.isfinite().all()
            assert not torch.allclose(hard, baseline)
            torch.testing.assert_close(model(x), baseline)
            assert not model.timing._forward_hooks
