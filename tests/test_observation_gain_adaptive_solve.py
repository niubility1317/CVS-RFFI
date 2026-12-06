from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as restoration
from experiments.pamf_lora_main.observation_gain_clean_source import (
    ADAPTIVE_SOLVE_RUN, CONTEXT_SCALE_RUN, RELAXATION_RUN, SOLVE_GRAM_RUN, TRIALS, readouts, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_projected_direction import RECIPE


class IdentityAction:
    def apply(self, value):
        return value

    def adjoint(self, value):
        return value


def recipe(arm):
    return recipe_for(RECIPE, TRIALS[ADAPTIVE_SOLVE_RUN][arm])


def test_first_step_fit_has_the_correct_strength_and_only_trains_that_coefficient():
    gradient = torch.randn(2, 256, dtype=torch.complex64, requires_grad=True)
    target = (.6 * gradient.detach()).requires_grad_()
    correct = torch.full((2, 1), 1.5)
    zero = restoration.first_step_strength_error(correct, gradient, target, IdentityAction(), None)
    torch.testing.assert_close(zero, torch.zeros_like(zero), atol=1e-12, rtol=0)
    initial = torch.full((2, 1), .7, requires_grad=True)
    error = restoration.first_step_strength_error(initial, gradient, target, IdentityAction(), None)
    error.backward()
    assert (initial.grad < 0).all() and gradient.grad is None and target.grad is None
    unchanged = restoration.first_step_strength_error(initial, torch.zeros_like(gradient), target, IdentityAction(), None)
    assert unchanged.item() == 0.


@pytest.mark.parametrize("length", (256, 8192))
def test_adaptive_weight_enters_each_real_native_solve_and_supports_fixed_readouts(length):
    torch.manual_seed(1904)
    cfg = recipe("guided_strength")
    model = restoration.ObservationGainRestorer(cfg["model"])
    raw = torch.randn(2, length, dtype=torch.complex64)
    with torch.no_grad():
        model.phase[-1].bias[0] = .08
        for override in (None, .7, 3.):
            with patch.object(restoration, "proximal", wraps=restoration.proximal) as solve:
                result = model._restore(raw, fixed_solve_weight=override)
            assert solve.call_count == 2 and result.restored.shape == raw.shape
            assert result.restored.isfinite().all()
            for stage, call in zip(result.stages, solve.call_args_list, strict=True):
                assert call.args[4] == 4
                torch.testing.assert_close(stage.solve_weight, call.args[3])
                torch.testing.assert_close(stage.solve_weight, torch.full_like(stage.solve_weight, override or .7))
        model.solve_strength_head.net[-1].bias.fill_(1.5)
        learned = model._restore(raw, solve_direction_target=raw)
        ordinary = model._restore(raw)
        torch.testing.assert_close(learned.restored, ordinary.restored, atol=0, rtol=0)
        assert ordinary.solve_direction_error is None
        assert learned.solve_direction_error.isfinite()
        assert all(((stage.solve_weight > .7) & (stage.solve_weight < 3.)).all() for stage in learned.stages)


def test_auxiliary_only_updates_the_new_head_while_the_training_objective_accepts_both_variants():
    torch.manual_seed(272)
    base = recipe_for(RECIPE, TRIALS[SOLVE_GRAM_RUN]["gram_base"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.83 + .15j) * clean
    noise = .2 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.83 + .15j) * probe, probe_adjoint_target=(.83 - .15j) * probe)
    for arm, auxiliary in (("learned_strength", 0.), ("guided_strength", .375)):
        cfg = recipe(arm)
        assert cfg["model"] == dict(base["model"], adaptive_solve_strength=True)
        assert cfg["loss"] == dict(base["loss"], solve_direction=auxiliary)
        assert cfg["optimizer"] == base["optimizer"]
        model = restoration.ObservationGainRestorer(cfg["model"])
        with torch.no_grad():
            # The identity initialization can otherwise leave no observable first CG step.
            model.phase[-1].bias[0] = .1
        total, terms = objective(model, batch, cfg["loss"])
        assert total.isfinite()
        if auxiliary:
            terms["solve_direction"].backward()
            grad = model.solve_strength_head.net[-1].weight.grad
            assert grad.isfinite().all() and grad.abs().max() > 0
            assert all(p.grad is None for name, p in model.named_parameters() if "solve_strength_head" not in name)
        else:
            assert "solve_direction" not in terms
    assert readouts(ADAPTIVE_SOLVE_RUN)[-2:] == ("fixed_weak_solve", "fixed_strong_solve")



def test_relaxation_is_measured_on_the_completed_step_and_has_bounded_target():
    class Shift:
        def apply(self, wave):
            return wave.roll(3, dims=-1)

    update = torch.randn(3, 256, dtype=torch.complex64, requires_grad=True)
    proposal = torch.randn_like(update, requires_grad=True)
    alphas = torch.tensor([.35, -.8, 3.5])[:, None]
    timing = Shift()
    target = timing.apply(proposal.detach() + alphas * update.detach()).requires_grad_()
    optimal = alphas.clamp(*restoration.SOLVE_RELAXATION_BOUNDS)
    torch.testing.assert_close(restoration.solve_relaxation_error(optimal, update, proposal, target, timing),
                               torch.tensor(0.), atol=1e-12, rtol=0.)
    amounts = torch.full((3, 1), 1., requires_grad=True)
    loss = restoration.solve_relaxation_error(amounts, update, proposal, target, timing)
    loss.backward()
    assert amounts.grad[:, 0].sign().tolist() == [1., 1., -1.]
    assert update.grad is proposal.grad is target.grad is None


def test_postsolve_relaxation_fixed_readouts_preserve_full_and_half_paths():
    torch.manual_seed(130)
    cfg = recipe_for(RECIPE, TRIALS[RELAXATION_RUN]["guided_step"])
    unguided = recipe_for(RECIPE, TRIALS[RELAXATION_RUN]["learned_step"])
    assert cfg["model"] == unguided["model"]
    assert cfg["loss"] == {**unguided["loss"], "solve_relaxation_target": .375}
    base = recipe_for(RECIPE, TRIALS[CONTEXT_SCALE_RUN]["context_blind"])
    control = restoration.ObservationGainRestorer(base["model"])
    model = restoration.ObservationGainRestorer(cfg["model"])
    model_state = model.state_dict()
    control.load_state_dict({key: model_state[key] for key in control.state_dict()})
    raw = torch.randn(2, 256, dtype=torch.complex64, requires_grad=True)
    with torch.no_grad():
        full = model._restore(raw, fixed_solve_relaxation=(1., 1.), capture=True)
        half = model._restore(raw, fixed_solve_relaxation=(1., .5), capture=True)
        torch.testing.assert_close(full.restored, control(raw), rtol=0, atol=0)
        torch.testing.assert_close(half.stages[1].trajectory[1], full.stages[1].trajectory[1], rtol=0, atol=0)
        _, proposal, solved = full.stages[1].trajectory
        torch.testing.assert_close(half.restored, full.timing.apply(torch.lerp(proposal, solved, .5)))
    target = (.8 * raw.detach()).requires_grad_()
    guide = model._restore(raw, solve_relaxation_target=target)
    torch.testing.assert_close(guide.stages[0].solve_relaxation, torch.ones(2, 1))
    guide.solve_relaxation_error.backward()
    assert target.grad is None and raw.grad is None
    assert model.solve_relaxation_head.net[-1].weight.grad.abs().max() > 0
    assert all(parameter.grad is None for name, parameter in model.named_parameters()
               if not name.startswith("solve_relaxation_head."))
    assert readouts(RELAXATION_RUN)[-3:] == ("context_off", "fixed_full_step", "fixed_second_half_step")


def test_source_objective_trains_step_guidance_and_preserves_cg_budget():
    torch.manual_seed(1930)
    cfg = recipe_for(RECIPE, TRIALS[RELAXATION_RUN]["guided_step"])
    model = restoration.ObservationGainRestorer(cfg["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    err = .25 * torch.randn(2, 2, 256, dtype=torch.complex64)
    signal = .81 * clean
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + err, noise=err,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=probe, probe_adjoint_target=probe)
    total, losses = objective(model, batch, cfg["loss"])
    assert total.isfinite() and losses["solve_relaxation_target"].isfinite()
    total.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    assert (model.config["solve_strength"], model.config["cg_steps"]) == (.7, 4)
