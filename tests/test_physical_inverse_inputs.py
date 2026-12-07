import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from test_observation_gain_joint_dose import config


class ScalarReceiveAction:
    def __init__(self, response):
        self.response = response

    def apply(self, iq):
        return iq * self.response

    def adjoint(self, iq):
        return iq * self.response.conjugate()


@pytest.mark.parametrize("length", [256, 8192])
@torch.no_grad()
def test_exact_disturbance_is_subtracted_once_and_exact_action_enters_the_same_solve(length):
    from experiments.pamf_lora_main import physical_inverse_inputs as probe

    torch.manual_seed(176)
    cfg = config(source.R168_STUDENT_RUN, "ridge005")
    model = gain.ObservationGainRestorer(cfg["model"]).eval()
    model.stage.direction.bias.fill_(.12)
    model.stage.innovation_gain.net[-1].bias.fill_(.20)
    # The configured dose now responds to the reference equation rather than staying at initialization.
    dose = model.joint_dose.net
    dose[0].weight.zero_()
    dose[0].bias.zero_()
    dose[0].weight[0, 3] = 1.
    dose[-1].weight[0, 0] = 1.
    oracle = ScalarReceiveAction(.61 + .27j)
    signal = oracle.apply(.6 * torch.randn(2, length, dtype=torch.complex64))
    received = signal + .3 * torch.randn_like(signal)

    waves, metrics = probe.readouts(model, received, signal, oracle)
    mapped = dict(zip(probe.MODES, waves, strict=True))
    torch.testing.assert_close(mapped["learned"], model(received))
    assert (mapped["exact_action_noise"] - mapped["exact_noise"]).abs().mean() > .03
    for mode in ("exact_noise", "exact_action_noise"):
        for i in (1, 2):
            assert max(metrics[f"{mode}_stage{i}_remaining_noise_ratio"]) < 1e-6

    # The newly initialized temporal prior has zero edit, leaving the fixed physical equation.
    timing = model._restore(received, capture=True).timing
    weight = 1. / cfg["model"]["physical_inverse_ridge"]
    expected = weight * (oracle.adjoint(signal) + .05 * timing.advance(signal))
    expected /= 1. + weight * abs(oracle.response) ** 2
    torch.testing.assert_close(mapped["exact_action_noise"], expected, rtol=1e-4, atol=1e-5)
    assert min(metrics["learned_operator_error_ratio"]) > 0.
    assert max(metrics["exact_action_stage1_noise_change_ratio"]) < 1e-7
    assert max(metrics["exact_action_stage1_dose_change"]) < 1e-7
    assert max(metrics["exact_action_stage1_trajectory_change_ratio"]) > .02
