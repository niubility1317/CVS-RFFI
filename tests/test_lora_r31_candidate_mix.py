"""Exercise the learned complex mixer and the native deployment constraints."""

import torch

from experiments.pamf_lora_main.w24_observation_residual import chirp_shape
from experiments.pamf_lora_main.w24_r31_candidate_mix import CandidateMixer
from experiments.pamf_lora_main.w24_r31_candidate_mix_fit import loss, prepare, readout, verify_geometry
from experiments.pamf_lora_main.w24_r31_native_transfer import realize_edit


def test_mixer_starts_at_r174_and_learns_within_same_dose():
    torch.manual_seed(71)
    base = torch.randn(2, 8192, dtype=torch.complex64)
    observed = base + .2 * torch.randn_like(base)
    old = chirp_shape(.012 * torch.randn_like(base), base)
    radius = torch.tensor([3., 3.], dtype=torch.float64)
    active = torch.tensor([True, False])
    inputs = observed, base - old, base, old, radius, active
    initial = realize_edit(.015 * torch.randn_like(base), base, old, radius, active)
    origin = realize_edit(.010 * torch.randn_like(base), base, old, radius, active)
    experts = tuple(realize_edit(.04 * torch.randn_like(base), base, old, radius, active) for _ in range(4))
    exact = experts[1] - origin
    prepared = prepare(inputs, initial, origin, experts)
    model = CandidateMixer()
    outputs = readout(model, prepared, controls=True)
    verify_geometry(prepared, outputs)
    torch.testing.assert_close(outputs[0], outputs[-1], atol=2e-6, rtol=1e-5)
    objective = loss(lambda wave: wave[..., 32:-32], outputs[-1], exact, outputs[0], active)
    objective.backward()
    assert torch.isfinite(model.weights.weight.grad).all() and torch.count_nonzero(model.weights.weight.grad)
    with torch.no_grad():
        model.weights.bias.fill_(.25)
        outputs = readout(model, prepared, controls=True)
        verify_geometry(prepared, outputs)
        assert (outputs[-1] - outputs[0]).norm() > .001
