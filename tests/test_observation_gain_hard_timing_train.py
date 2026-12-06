import copy
import json
from pathlib import Path

import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import (
    HARD_TIMING_RUN, TIMING_GRADIENT_RUN, TRIALS, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_discrete_timing_probe import hard_timing_output
from experiments.pamf_lora_main.observation_gain_train import fit


def test_hard_timing_matches_same_weight_diagnostic_for_both_native_lengths():
    torch.set_num_threads(2)
    cfg = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    parent = recipe_for(cfg, TRIALS[TIMING_GRADIENT_RUN]["project_conflict"])
    for name, trial in TRIALS[HARD_TIMING_RUN].items():
        result = recipe_for(cfg, trial)
        assert result["loss"] == parent["loss"]
        assert result["sampling"] == parent["sampling"]
        assert {k: v for k, v in result["optimizer"].items() if k != "stream_source"} == parent["optimizer"]
        soft = ObservationGainRestorer(parent["model"]).eval()
        hard = ObservationGainRestorer(result["model"]).eval()
        hard.load_state_dict(soft.state_dict())
        with torch.no_grad():
            soft.timing.net[-1].bias.fill_(0.)
            hard.load_state_dict(soft.state_dict())
            for length in (256, 8192):
                x = torch.randn(2, length, dtype=torch.complex64)
                torch.testing.assert_close(hard(x), hard_timing_output(soft, x, trial["timing_hard_threshold"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU is needed to compare device and streamed source paths")
def test_streamed_and_resident_source_produce_the_same_update():
    torch.set_num_threads(2)
    base = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    cfg = recipe_for(base, TRIALS[HARD_TIMING_RUN]["hard05"])
    cfg["optimizer"]["steps"] = 1
    torch.manual_seed(19)
    clean = torch.randn(20, 256, dtype=torch.complex64)
    noise = .1 * torch.randn(20, 2, 256, dtype=torch.complex64)
    cpu = {"clean":clean, "reference":clean, "signal":clean, "observed":clean[:,None,:]+noise,
           "noise":noise, "causal":torch.tensor([False,True]*10)}
    streamed, proof = fit("observation", cfg, cpu, 5, 20, 2026120541)
    assert proof["stream_source"] is True
    resident_cfg = copy.deepcopy(cfg)
    resident_cfg["optimizer"]["stream_source"] = False
    resident, proof2 = fit("observation", resident_cfg, {k:v.cuda() for k,v in cpu.items()}, 5, 20, 2026120541)
    assert proof2["stream_source"] is False
    for a,b in zip(streamed.parameters(), resident.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
