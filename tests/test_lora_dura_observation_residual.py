import pytest
import torch

from experiments.pamf_lora_main.w24_native_dura import NativeDura
from experiments.pamf_lora_main.w24_observation_residual import ObservationResidual
from experiments.pamf_restoration.models import pair


def test_residual_initially_identity_and_learns_complex_noise():
    model = ObservationResidual()
    observed = torch.randn(2, 256, dtype=torch.complex64)
    predicted = 0.7j * observed
    noise = model(observed, predicted)
    assert torch.equal(noise, torch.zeros_like(observed))
    objective = (noise - (observed - predicted)).abs().square().mean()
    objective.backward()
    assert model.network[-1].weight.grad.abs().sum() > 0


def test_corrected_observation_reaches_each_solver_but_prior_keeps_raw_iq(monkeypatch):
    class Identity:
        def __call__(self, x):
            return x

        def adjoint(self, x):
            return x

    model = NativeDura()
    observed = torch.randn(1, 8192, dtype=torch.complex64)
    corrected = observed * 0.4j
    prior_inputs, measurements = [], []

    class Prior(torch.nn.Module):
        def forward(self, features):
            prior_inputs.append(features)
            return features[:, :2] * 0

    def solve(_, measured, proposal, variance, *, steps, initial):
        measurements.append(measured)
        return measured

    model.priors = torch.nn.ModuleList([Prior() for _ in range(3)])
    monkeypatch.setattr('experiments.pamf_lora_main.w24_native_dura.weighted_map', solve)
    received = pair(observed)
    coarse = torch.zeros_like(received)
    variance = torch.ones(1)
    base = model.unroll(received, coarse, Identity(), variance)
    off = model.unroll(received, coarse, Identity(), variance, measurement=observed)
    assert torch.equal(base, off)
    outputs = model.unroll(received, coarse, Identity(), variance, measurement=corrected)
    assert torch.equal(outputs, pair(corrected))
    assert all(torch.equal(x, corrected) for x in measurements[-3:])
    assert all(torch.equal(x[:, :2], received) for x in prior_inputs[-3:])
    first_innovation = pair(corrected)
    first_innovation = first_innovation / (first_innovation.square().mean() + 1e-6).sqrt()
    torch.testing.assert_close(prior_inputs[-3][:, 6:8], first_innovation)
    with pytest.raises(ValueError, match='measurement'):
        model.unroll(received, coarse, Identity(), variance, measurement=corrected[:, :-1])
