import torch

from experiments.pamf_lora_main.w24_observation_residual import chirp_shape
from experiments.pamf_lora_main.w24_r31_fixed_dose import redirect_edit
from experiments.pamf_lora_main.w24_r31_local_signature import correlation_rows, readout, signature_space
from experiments.pamf_lora_main.w24_r31_native_transfer import realize_edit


def test_centered_lag_and_image_rows_match_autograd():
    torch.manual_seed(195)
    signal = torch.randn(2, 64, dtype=torch.complex64, requires_grad=True)
    centered = signal - signal.mean(-1, keepdim=True)
    for image in (False, True):
        early = centered[..., :-4]
        value = (centered[..., 4:] * (early if image else early.conj())).sum()
        obtained = correlation_rows(signal, 4, image=image)
        expected = tuple(torch.autograd.grad(part, signal, retain_graph=True)[0] for part in (value.real, value.imag))
        for actual, wanted in zip(obtained, expected, strict=True):
            torch.testing.assert_close(actual, wanted)


def test_local_space_is_orthogonal_and_exchange_preserves_constraints():
    exercise('cpu')


def exercise(device):
    torch.manual_seed(195)
    base, anchor, signal = (torch.randn(2, 8192, dtype=torch.complex64, device=device) for _ in range(3))
    carrier = torch.polar(torch.ones_like(base.real), base.real).reshape(2, 8, 1024)
    linear, delayed = (signature_space(base + .03 * signal, carrier, base, delayed=value) for value in (False, True))
    assert torch.all(delayed.rank() > linear.rank())
    for space in (linear, delayed):
        projected = space.project(signal)
        torch.testing.assert_close(space.project(projected), projected, atol=4e-6, rtol=2e-5)
        torch.testing.assert_close(chirp_shape(projected, base), projected, atol=4e-6, rtol=2e-5)
    active = torch.tensor([True, False], device=device)
    old = .04 * chirp_shape(anchor, base)
    radius = torch.tensor([1.35, .5], device=device, dtype=torch.float64)
    origin = realize_edit(.02 * signal, base, old, radius, active)
    nominal = realize_edit(.015 * signal.roll(4, -1), base, old, radius, active)
    legacy = redirect_edit(anchor, origin, nominal, base, old, radius, active)
    learned = redirect_edit(signal.roll(9, -1), origin, nominal, base, old, radius, active)
    inputs = signal, anchor, base, old, radius, active
    mixed = readout(delayed, legacy, learned, inputs, origin)
    for edit, donor in zip(mixed, (learned, legacy), strict=True):
        torch.testing.assert_close((edit - origin).norm(dim=-1), (nominal - origin).norm(dim=-1), atol=3e-5, rtol=5e-4)
        torch.testing.assert_close(delayed.project(edit - donor), torch.zeros_like(edit), atol=3e-6, rtol=0.)
        assert torch.all((old+edit).norm(dim=-1)[active] <= radius[active]+2e-5)
        assert torch.count_nonzero(edit[~active]) == 0
