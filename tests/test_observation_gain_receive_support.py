import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_receive_support as support
from experiments.pamf_lora_main import observation_gain_residual_oracle as runner
from experiments.pamf_lora_main.shared_iq_restorer import power
from test_observation_gain_paired_innovation import config


def test_normal_resolution_removes_a_receive_null_direction_and_preserves_the_norm_controls():
    class Diagonal:
        def apply(self, x):
            return x * torch.tensor([1., 2., 0.], dtype=x.real.dtype)

        adjoint = apply

    original = torch.tensor([[.5 + .2j, .8 - .7j, -.71 + .15j]], dtype=torch.complex128)
    zero = torch.zeros_like(original)
    equation = gain.JointEquation(zero, original, zero, Diagonal(), .7, 4, None, .6)
    projected, observed = support.rhs_readout(equation, zero, "supported")
    dose, _ = support.rhs_readout(equation, zero, "same_dose", target_norm=power(projected).sqrt())
    direction, _ = support.rhs_readout(equation, zero, "same_direction_norm", target_norm=power(original).sqrt())
    normal = .7 * torch.tensor([1., 4., 0.], dtype=original.real.dtype)
    torch.testing.assert_close(projected, original * normal / (1.6 + normal), atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(power(dose), power(projected))
    torch.testing.assert_close(power(direction), power(original))
    assert projected[0, 2] == direction[0, 2] == 0. and dose[0, 2] != 0.
    assert not observed["fallback_dose_count"].any()
    null = original.clone()
    null[:, :2] = 0
    matched, null_stats = support.rhs_readout(equation._replace(prior_rhs=null), zero, "same_direction_norm",
                                             target_norm=power(null).sqrt())
    torch.testing.assert_close(matched, null)
    assert null_stats["fallback_dose_count"].all()


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_receive_support_reaches_both_solves_on_native_packets(length):
    torch.manual_seed(156)
    model = gain.ObservationGainRestorer(config("peer_calibration")["model"]).eval()
    model.coarse.net[-1].bias.fill_(.3)
    model.stage.prior.bias.fill_(.3)
    model.stage.innovation_gain.net[-1].bias.fill_(-.2)
    raw = .027 * torch.randn(2, length, dtype=torch.complex64)
    outputs, metrics = support.readouts(model, raw, None, None)
    for wave in outputs:
        assert wave.shape == raw.shape and wave.isfinite().all()
    torch.testing.assert_close(outputs[1], model(raw), atol=0, rtol=0)
    assert not torch.allclose(outputs[3], outputs[1])
    assert metrics["supported_stage_2_accepted_norm"] != metrics["supported_stage_1_accepted_norm"]
    for index in (1, 2):
        dose = f"same_dose_stage_{index}"
        direction = f"same_direction_norm_stage_{index}"
        torch.testing.assert_close(torch.tensor(metrics[dose + "_accepted_norm"]),
                                   torch.tensor(metrics[f"supported_stage_{index}_accepted_norm"]))
        torch.testing.assert_close(torch.tensor(metrics[direction + "_accepted_norm"]),
                                   torch.tensor(metrics[f"baseline_stage_{index}_rhs_norm"]))
    assert runner.diagnostic(runner.RECEIVE_SUPPORT_RUN).modes == support.MODES
    with pytest.raises(ValueError, match="frozen fixed joint real-gain"):
        model._restore(raw, solve_gain_mode="off", joint_learned_transform=lambda e, g: g + e.prior_rhs)
