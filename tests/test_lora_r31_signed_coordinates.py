import torch

from experiments.pamf_lora_main.w24_observation_residual import CHIRP_POINTS
from experiments.pamf_lora_main.w24_r31_direction_metric import Start
from experiments.pamf_lora_main.w24_r31_local_signature import TILE, SignatureSpace, signature_space
from experiments.pamf_lora_main.w24_r31_signed_coordinates import SignedNoiseCoordinates, sibling_components


def test_sibling_labels_use_physical_scale_and_exclude_current_draw():
    scale = torch.tensor([[1.], [2.], [4.], [1.], [1.], [1.]])
    physical = torch.tensor([[2.], [4.], [6.], [1.], [2.], [3.]])
    target = (physical / scale).to(torch.complex64).expand(-1, TILE)
    rows = torch.full((6, 1, 1, 1, TILE), TILE ** -.5, dtype=torch.complex64)
    gain = torch.zeros((6, 1, CHIRP_POINTS), dtype=torch.complex64)
    # The labels are projected into each current observation's frame.
    space = SignatureSpace(rows.expand(-1, -1, CHIRP_POINTS // TILE, -1, -1), gain)
    target = target.repeat(1, CHIRP_POINTS // TILE)
    active = torch.tensor([True, True, True, True, False, True])
    stable, single, valid = sibling_components(space, target, scale, active)
    torch.testing.assert_close(stable[:3, 0].real * scale[:3, 0], torch.tensor([5., 4., 3.]))
    torch.testing.assert_close(single[:3, 0].real * scale[:3, 0], torch.tensor([-3., 0., 3.]))
    torch.testing.assert_close(stable + single, target)
    assert valid.tolist() == [True, True, True, False, False, False]


def test_coordinates_start_at_parent_and_learn_both_local_heads():
    generator = torch.Generator().manual_seed(196)
    carrier = torch.polar(torch.ones(1, 8, CHIRP_POINTS), torch.rand(1, 8, CHIRP_POINTS, generator=generator))
    base = carrier.flatten(1)
    ramp = torch.linspace(.01, .1, CHIRP_POINTS).repeat(1, 8)
    legacy = base * ramp
    start = Start(legacy / 2, legacy, carrier, torch.full((1, 1, 1), .2))
    inputs = base + 2j * legacy, base + 1j * legacy, base, legacy * 0, torch.ones(1), torch.ones(1, dtype=torch.bool)
    model = SignedNoiseCoordinates()
    parts = model.native_parts(inputs, legacy, legacy * 0, start)
    assert all(torch.count_nonzero(part) == 0 for part in parts)
    space = signature_space(base + legacy, carrier, base, delayed=True)
    objective = sum((space.project(part) * (1j * legacy).conj()).real.sum() for part in parts)
    gradients = torch.autograd.grad(objective, (model.stable.weight, model.private.weight))
    assert all(gradient.isfinite().all() and gradient.count_nonzero() for gradient in gradients)
