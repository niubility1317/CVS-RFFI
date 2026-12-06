import json
from pathlib import Path

import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer, normal_equation_direction_error
from experiments.pamf_lora_main.observation_gain_clean_source import (
    OPERATOR_PROBE_RUN, PROJECTED_DIRECTION_RUN, TRIALS, operator_probe_pool, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from experiments.pamf_lora_main.shared_iq_restorer import PacketTiming


RECIPE = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())


def test_the_two_new_recipes_only_reallocate_the_same_direction_budget():
    reference = recipe_for(RECIPE, TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"])
    direct = recipe_for(RECIPE, TRIALS[PROJECTED_DIRECTION_RUN]["projected_direction"])
    mixed = recipe_for(RECIPE, TRIALS[PROJECTED_DIRECTION_RUN]["mixed_direction"])
    for recipe in (direct, mixed):
        assert recipe["loss"].pop("projected_noise_direction") + recipe["loss"]["noise_direction"] == .5
        recipe["loss"]["noise_direction"] = .5
        assert recipe == reference


@pytest.mark.parametrize("length", (256, 8192))
def test_projected_angular_error_preserves_sign_and_freezes_the_projection(length):
    cfg = recipe_for(RECIPE, TRIALS[PROJECTED_DIRECTION_RUN]["projected_direction"])["model"]
    model = ObservationGainRestorer(cfg)
    reference = torch.randn(2, length, dtype=torch.complex64)
    zeros = torch.zeros((2, 1))
    timing = PacketTiming(zeros, zeros, 24)
    action = model.receive_action(reference, reference, timing, torch.zeros_like(reference))
    precision = torch.linspace(.7, 1.3, length).repeat(2, 1).requires_grad_()
    estimate = (.3 * reference + .2j * reference).requires_grad_()
    matched = normal_equation_direction_error(.3 * reference, reference, action, precision)
    inverted = normal_equation_direction_error(-reference, reference, action, precision)
    loss = normal_equation_direction_error(estimate, reference, action, precision)
    loss.backward()
    assert matched.item() < 0.002 and inverted.item() > 1.999
    assert precision.grad is None and all(p.grad is None for p in model.parameters())
    assert torch.isfinite(estimate.grad).all() and estimate.grad.abs().max() > 0
    empty = normal_equation_direction_error(estimate, torch.zeros_like(reference), action, precision)
    assert empty.item() == 0.


def test_source_loss_uses_both_stages_without_changing_inference():
    recipe = recipe_for(RECIPE, TRIALS[PROJECTED_DIRECTION_RUN]["mixed_direction"])
    model = ObservationGainRestorer(recipe["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    noise = .08 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise,
                 noise=noise, causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=probe, probe_adjoint_target=probe)
    loss, costs = objective(model, batch, recipe["loss"])
    assert torch.isfinite(loss) and torch.isfinite(costs["projected_noise_direction"])
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        flat = batch["observed"].flatten(0, 1)
        audited = model._restore(flat, direction_supervision=noise.flatten(0, 1))
        assert audited.projected_direction_error is not None
        torch.testing.assert_close(model(flat), audited.restored, rtol=0, atol=0)


def test_projected_direction_reuses_only_the_completed_same_side_probe_cache(tmp_path):
    parent = tmp_path / "runs" / OPERATOR_PROBE_RUN
    parent.mkdir(parents=True)
    state = parent / "state.json"
    state.write_text('{"status":"SOURCE_SCORED","target_reads":0}', encoding="utf-8")
    assert operator_probe_pool(PROJECTED_DIRECTION_RUN, tmp_path, tmp_path / "new", "wisig") == parent / "wisig"
    state.write_text('{"status":"SOURCE_SCORED","target_reads":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="R105"):
        operator_probe_pool(PROJECTED_DIRECTION_RUN, tmp_path, tmp_path / "new", "wisig")
