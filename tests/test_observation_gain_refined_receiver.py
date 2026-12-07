from unittest.mock import patch

import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import applied_measurement_correction, objective
from test_observation_gain_joint_dose import config


def test_refined_receive_action_uses_the_first_solve_and_supplies_the_second_equation():
    torch.manual_seed(182)
    base_recipe = config(source.PHASE_ALIGNED_INVERSE_RUN, "phase_aligned")
    recipe = config(source.REFINED_RECEIVER_RUN, "refined_receiver")
    model = gain.ObservationGainRestorer(recipe["model"])
    base = gain.ObservationGainRestorer(base_recipe["model"])
    assert recipe["optimizer"] == base_recipe["optimizer"]
    assert recipe["loss"] == base_recipe["loss"]
    assert recipe["model"] == {**base_recipe["model"], "refine_receive_action": True}
    with torch.no_grad():
        model.stage.prior.bias.fill_(.18)
        model.stage.direction.bias.fill_(-.11)
        model.fir.net[-1].bias.fill_(.06)
        # Make one FIR coefficient depend on the measured reference discrepancy.
        model.fir.net[0].weight[0, -2] = 3.
        model.fir.net[-1].weight[model.fir.half_width + 1, 0] = .4
    base.load_state_dict(model.state_dict())
    clean = torch.randn(2, 256, dtype=torch.complex64)
    probe = torch.randn_like(clean)
    signal = .89 * clean
    noise = .1 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, noise=noise,
                 observed=signal[:, None] + noise, causal=torch.tensor([False, True]),
                 action_probe=probe, probe_forward_target=.89 * probe, probe_adjoint_target=.89 * probe)
    observed = batch["observed"].flatten(0, 1)
    reference = clean.repeat_interleave(2, dim=0)
    observations = dict(capture=True, capture_joint=True, reference=reference,
                        action_probe=probe.repeat_interleave(2, dim=0), probe_adjoint=True)
    with patch.object(model, "receive_action", wraps=model.receive_action) as estimate:
        restored = model._restore(observed, **observations)
    assert estimate.call_count == 2
    first, second = restored.stages
    torch.testing.assert_close(estimate.call_args_list[1].args[1], first.trajectory[2] / gain.rms(observed))
    assert not estimate.call_args_list[1].args[1].requires_grad
    assert first.equation.action is not second.equation.action
    torch.testing.assert_close(restored.refined_action.probe_forward, second.equation.action.apply(observations["action_probe"]))
    torch.testing.assert_close(restored.refined_action.probe_adjoint, second.equation.action.adjoint(observations["action_probe"]))
    baseline = base._restore(observed, **observations)
    disabled = model._restore(observed, refine_action_off=True, **observations)
    torch.testing.assert_close(first.trajectory[2], baseline.stages[0].trajectory[2])
    torch.testing.assert_close(disabled.restored, baseline.restored, rtol=0., atol=0.)
    assert not torch.equal(restored.restored, disabled.restored)
    loss, terms = objective(model, batch, recipe["loss"])
    assert torch.isfinite(loss)
    target = batch["probe_forward_target"].repeat_interleave(2, dim=0)
    scale = gain.power(target).clamp_min(1e-5)
    err = sum((gain.power(item - target) / scale).mean()
              for item in (restored.probe_forward, restored.refined_action.probe_forward)) / 2
    torch.testing.assert_close(terms["operator_probe_forward"], err)
    terms["operator_probe_forward"].backward()
    assert model.fir.net[-1].bias.grad.norm() > 0.


def test_refined_receiver_uses_first_solve_measurement_and_keeps_the_raw_readout():
    for length in (256, 8192):
        torch.manual_seed(186)
        config_raw = config(source.REFINED_RECEIVER_RUN, "refined_receiver")
        config_carried = config(source.CARRIED_RECEIVER_RUN, "carried_receiver")
        assert config_carried["model"] == {**config_raw["model"], "refine_on_carried_observation": True}
        assert config_carried["loss"] == config_raw["loss"]
        assert config_carried["optimizer"] == config_raw["optimizer"]
        y = torch.randn(2, length, dtype=torch.complex64)
        original = gain.ObservationGainRestorer(config_raw["model"])
        model = gain.ObservationGainRestorer(config_carried["model"])
        with torch.no_grad():
            model.stage.direction.bias.fill_(.15)
            model.stage.prior.bias.fill_(.11)
            model.fir.net[-1].weight[model.fir.half_width + 1, 0] = .2
        original.load_state_dict(model.state_dict())
        with patch.object(model, "receive_action", wraps=model.receive_action) as calls:
            result = model._restore(y, capture=True, capture_joint=True)
        assert calls.call_count == 2
        first, second = result.stages
        actual = (y - applied_measurement_correction(first)) / gain.rms(y)
        anchor, state, timing, repeat = calls.call_args_list[1].args
        torch.testing.assert_close(anchor, timing.advance(actual))
        torch.testing.assert_close(state, first.trajectory[2] / gain.rms(y))
        torch.testing.assert_close(repeat, gain.periodic_innovation(actual))
        assert not state.requires_grad and not repeat.requires_grad
        assert not torch.allclose(anchor, calls.call_args_list[0].args[0])
        assert second.equation.action is not first.equation.action
        restored_from_raw = model._restore(y, reestimate_from_raw=True, capture=True)
        torch.testing.assert_close(result.restored, model(y), rtol=0, atol=0)
        torch.testing.assert_close(restored_from_raw.restored, original(y), rtol=0, atol=0)
        torch.testing.assert_close(first.trajectory[2], restored_from_raw.stages[0].trajectory[2], rtol=0, atol=0)
