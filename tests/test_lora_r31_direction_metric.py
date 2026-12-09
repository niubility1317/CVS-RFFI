import torch

from experiments.pamf_lora_main.w24_r31_direction_metric import (
    IQ_BLOCK, W24_BLOCKS, DirectionRefinement, Start, repeat_metric, wavelet_blocks, weighted_error,
)
from experiments.pamf_lora_main.w24_r31_direction_metric_fit import RepeatMoments
from experiments.pamf_lora_main.w24_r31_fixed_dose import redirect_edit
from experiments.pamf_lora_main.w24_r31_native_transfer import realize_edit


def test_orthogonal_region_metric_reduces_to_waveform_mse_with_identity():
    generator = torch.Generator().manual_seed(241)
    signal = torch.randn(2, 8, 432, dtype=torch.complex64, generator=generator)
    frame = torch.polar(torch.ones_like(signal.real), signal.real)
    weights = torch.eye(IQ_BLOCK).expand(W24_BLOCKS, -1, -1)
    assert wavelet_blocks(signal).shape == (2, 8, W24_BLOCKS, IQ_BLOCK)
    torch.testing.assert_close(weighted_error(signal, frame, weights), signal.abs().square().mean((1, 2)))


def test_repeat_calibration_removes_receiver_means_and_weights_reliable_detail():
    generator = torch.Generator().manual_seed(142)
    clean = torch.randn(20, 8, W24_BLOCKS, IQ_BLOCK, generator=generator, dtype=torch.float64)
    noise = torch.randn(clean.shape, generator=generator, dtype=clean.dtype)
    receiver = torch.arange(5).repeat_interleave(4)
    direct, offset = (RepeatMoments('cpu') for _ in range(2))
    direct.add(clean, noise, receiver)
    offset.add(clean + receiver.double()[:, None, None, None] * 100, noise, receiver)
    left, signal, noise_cov = direct.build()
    right, _, _ = offset.build()
    torch.testing.assert_close(left, right)
    assert torch.linalg.eigvalsh(left).min() > 0.
    assert torch.isfinite(signal).all() and torch.isfinite(noise_cov).all()

    clean_cov = torch.diag(torch.tensor([1., 1., .1, 0.]))[None]
    redraw_cov = torch.diag(torch.tensor([.1, 3., 1., 1.]))[None]
    diagonal = repeat_metric(clean_cov, redraw_cov)[0].diagonal()
    assert diagonal[0] > diagonal[1] > diagonal[3]


def test_initial_direction_is_r188_and_has_a_gradient_with_fixed_budget():
    generator = torch.Generator().manual_seed(117)
    base, observed, anchor = (torch.randn(2, 8192, dtype=torch.complex64, generator=generator) for _ in range(3))
    old = torch.zeros_like(base)
    radius = torch.tensor([.5, .5])
    active = torch.tensor([True, False])
    origin = realize_edit(anchor * .001, base, old, radius, active)
    nominal = realize_edit(observed * .002, base, old, radius, active)
    first = .01 * anchor
    legacy = redirect_edit(nominal - origin + first, origin, nominal, base, old, radius, active)
    carrier = torch.ones(2, 8, 1024, dtype=torch.complex64)
    state = Start(first, legacy, carrier, torch.ones(2, 1, 1))
    head = DirectionRefinement()
    _, _, matched, native = head((observed, anchor, base, old, radius, active), nominal, origin, state)
    torch.testing.assert_close(matched, legacy, atol=0., rtol=0.)
    assert torch.count_nonzero(native[~active]) == 0
    assert torch.all(native.norm(dim=-1) <= radius + 2e-5)
    gradient, = torch.autograd.grad((matched[0] - nominal[0]).abs().square().sum(), head.field.direct.weight)
    assert gradient.isfinite().all() and gradient.count_nonzero()
