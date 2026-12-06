import json
from pathlib import Path

import pytest
import torch
from experiments.pamf_lora_main.observation_gain_train import route_timing_gradients, clip_and_route_timing
from experiments.pamf_lora_main.observation_gain_clean_source import TIMING_GRADIENT_RUN, TIMING_SCALE_RUN, TRIALS, recipe_for


def test_conflicting_other_gradient_is_projected_without_altering_orthogonal_part():
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([-1., 3.])
    conflict = route_timing_gradients((p,), (torch.tensor([1., 0.]),), "project_conflict")
    assert conflict
    torch.testing.assert_close(p.grad, torch.tensor([1., 3.]))


def test_timing_only_and_nonconflicting_gradients():
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([-1., 3.])
    assert route_timing_gradients((p,), (torch.tensor([1., 0.]),), "timing_only")
    torch.testing.assert_close(p.grad, torch.tensor([1., 0.]))
    p.grad = torch.tensor([2., 3.])
    assert not route_timing_gradients((p,), (torch.tensor([1., 0.]),), "project_conflict")
    torch.testing.assert_close(p.grad, torch.tensor([2., 3.]))
    with pytest.raises(ValueError):
        route_timing_gradients((p,), (torch.tensor([1., 0.]),), "unknown")


def test_variants_match_timing4_apart_from_gradient_rule():
    config = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    baseline = recipe_for(config, TRIALS[TIMING_SCALE_RUN]["timing4"])
    for rule, trial in TRIALS[TIMING_GRADIENT_RUN].items():
        result = recipe_for(config, trial)
        assert result["model"] == baseline["model"]
        assert result["loss"] == baseline["loss"]
        assert result["sampling"] == baseline["sampling"]
        assert {k: v for k, v in result["optimizer"].items() if k != "timing_gradient_rule"} == baseline["optimizer"]
        assert result["optimizer"]["timing_gradient_rule"] == rule


def test_routing_preserves_baseline_other_gradients_after_global_clip():
    for mode in ("timing_only", "project_conflict"):
        timing = torch.nn.Parameter(torch.zeros(2))
        other = torch.nn.Parameter(torch.zeros(2))
        timing.grad = torch.tensor([-3., 4.])
        other.grad = torch.tensor([5., 12.])
        baseline_timing = torch.nn.Parameter(torch.zeros(2))
        baseline_other = torch.nn.Parameter(torch.zeros(2))
        baseline_timing.grad = timing.grad.clone()
        baseline_other.grad = other.grad.clone()
        torch.nn.utils.clip_grad_norm_((baseline_timing, baseline_other), 1.)
        clip_and_route_timing((timing, other), (timing,), (torch.tensor([4., 0.]),), mode, 1.)
        torch.testing.assert_close(other.grad, baseline_other.grad)
        assert torch.linalg.vector_norm(torch.cat((timing.grad, other.grad))) <= 1.000001
