import json
from math import atanh
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import ACTION_SUPPORT_RUN, LOCAL_STRUCTURE_RUN, TRIALS, recipe_for
from experiments.pamf_lora_main.observation_gain_train import fit, objective
from experiments.pamf_lora_main.shared_iq_restorer import PacketTiming


def recipe(arm):
    cfg = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    return recipe_for(cfg, TRIALS[ACTION_SUPPORT_RUN][arm])


def source_pair(length):
    clean = torch.randn(2, length, dtype=torch.complex64)
    noise = .05 * torch.randn(2, 2, length, dtype=torch.complex64)
    observed = clean[:, None] + noise
    return dict(clean=clean, reference=clean, signal=clean, observed=observed, noise=noise,
                causal=torch.tensor([False, True]))


def test_candidate_versions_differ_only_in_noise_budget():
    without_cap, with_cap = recipe("gain_delay"), recipe("bounded_noise")
    assert with_cap["model"].pop("bound_noise_by_innovation") is True
    assert with_cap == without_cap
    assert without_cap["model"]["cg_steps"] == 2 and without_cap["model"]["solve_strength"] == .7
    assert without_cap["loss"]["clean_action"] == 1.
    assert without_cap["optimizer"]["steps"] == TRIALS[LOCAL_STRUCTURE_RUN]["local025"]["steps"]
    assert "clean_teacher" not in without_cap["loss"]


@pytest.mark.parametrize("length", (256, 8192))
def test_gained_wide_action_is_native_and_matches_its_adjoint(length):
    model = ObservationGainRestorer(recipe("gain_delay")["model"])
    x = torch.zeros((1, length), dtype=torch.complex64)
    x[0, 24] = 1
    zeros = torch.zeros((1, 1))
    timing = PacketTiming(zeros, zeros, 24)
    with torch.no_grad():
        model.receive_gain.bias.fill_(atanh(.5))
        model.fir.net[-1].bias[32] = 1.
        action = model.receive_action(x, x, timing, torch.zeros_like(x))
        applied = action.apply(x)
        assert applied.shape == x.shape
        assert applied[0, 40].abs() > .05
        torch.testing.assert_close(applied[0, 24].real, torch.tensor(2.), atol=1e-6, rtol=0)
        v = torch.randn_like(x)
        torch.testing.assert_close((applied.conj() * v).sum(), (x.conj() * action.adjoint(v)).sum(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("length", (256, 8192))
def test_clean_projection_loss_backpropagates_into_receive_gain(length):
    spec = recipe("bounded_noise")
    model = ObservationGainRestorer(spec["model"])
    with torch.no_grad():
        model.receive_gain.bias.fill_(.2)
    total, costs = objective(model, source_pair(length), spec["loss"])
    assert torch.isfinite(total) and costs["clean_action"] > 0
    grad, = torch.autograd.grad(costs["clean_action"], model.receive_gain.bias)
    assert torch.isfinite(grad).all() and grad.abs().max() > 0


def test_zero_innovation_rejects_a_false_noise_proposal(monkeypatch):
    model = ObservationGainRestorer(recipe("bounded_noise")["model"])
    iq = torch.ones((1, 256), dtype=torch.complex64)
    zeros = torch.zeros((1, 1))
    action = SimpleNamespace(apply=lambda x: x, adjoint=lambda x: x, channel=SimpleNamespace(rotation=None))
    monkeypatch.setattr(model.timing, "forward", lambda _: PacketTiming(zeros, zeros, 24))
    monkeypatch.setattr(model, "receive_action", lambda *args: action)
    monkeypatch.setattr(model.stage, "noise", lambda *args: (iq, iq))
    output = model._restore(iq)
    for stage in output.stages:
        assert torch.equal(stage.noise, torch.zeros_like(iq))
    assert torch.equal(output.restored, iq)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("length", (256, 8192))
def test_registered_action_uses_a_finite_streamed_optimizer_step(length):
    spec = recipe("bounded_noise")
    spec["optimizer"].update(steps=1, effective_batch=2)
    model, evidence = fit("observation", spec, source_pair(length), 1, 1, 17)
    assert model.receive_gain.bias.isfinite().all()
    assert evidence["stream_source"] and evidence["steps"] == 1
