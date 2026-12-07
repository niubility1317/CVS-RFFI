from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain_train import native_probe_rotation, objective
from test_observation_gain_projected_direction import RECIPE


def test_source_probe_inputs_and_adjoints_transform_as_real_linear_operations():
    torch.manual_seed(151)
    clean, probe, received = (torch.randn(2, 31, dtype=torch.complex128) for _ in range(3))
    phase = torch.exp(1j * torch.tensor([-.27, 1.31], dtype=torch.float64)).unsqueeze(1)
    rotation = native_probe_rotation(clean, phase * clean)
    torch.testing.assert_close(rotation, phase.conj())

    def action(value):
        return (.48 + .22j) * value + (.2 - .07j) * value.conj()

    def adjoint(value):
        return (.48 - .22j) * value + (.2 - .07j) * value.conj()

    previous_forward = action(phase.conj() * probe)
    previous_adjoint = phase * adjoint(received)
    torch.testing.assert_close(action(rotation * probe), previous_forward)
    torch.testing.assert_close(rotation * previous_adjoint, adjoint(received))


@pytest.mark.parametrize("variant", ("native_phase", "native_output"))
def test_native_coordinate_objective_and_output_use_the_registered_frame(variant):
    torch.manual_seed(151)
    cfg = protocol.recipe_for(RECIPE, protocol.TRIALS[protocol.NATIVE_COORDINATE_RUN][variant])
    model = gain.ObservationGainRestorer(cfg["model"])
    raw, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    phase = torch.tensor([[.6 + .8j], [-.8 + .6j]])
    factor = .83 + .15j
    signal = factor * raw
    noise = .25 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=raw, reference=phase * raw, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=factor * phase.conj() * probe, probe_adjoint_target=factor.conjugate() * phase * probe)
    with patch.object(model, "_restore", wraps=model._restore) as restore:
        losses, components = objective(model, batch, cfg["loss"])
    inputs = restore.call_args_list[0].kwargs
    torch.testing.assert_close(inputs["action_probe"], (phase.conj() * probe).repeat_interleave(2, dim=0))
    torch.testing.assert_close(inputs["adjoint_action_probe"], probe.repeat_interleave(2, dim=0))
    assert all(components[key].isfinite() for key in ("operator_probe_forward", "operator_probe_adjoint", "joint_stability"))
    losses.backward()
    assert model.stage.prior.weight.grad.abs().max() > 0.
    with torch.no_grad():
        model.timing.net[-1].bias.fill_(6.)
        result = model._restore(raw, capture=True)
        assert bool((result.timing.gate == 1.).all())
        latent = result.stages[-1].trajectory[2]
        expected = result.timing.apply(latent) if variant == "native_phase" else latent
        torch.testing.assert_close(result.restored, expected, atol=1e-6, rtol=1e-6)
    assert protocol.readouts(protocol.NATIVE_COORDINATE_RUN)[-1] == "alternate_output_timing"
