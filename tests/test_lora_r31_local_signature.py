from types import SimpleNamespace

import torch

from experiments.pamf_lora_main.w24_observation_residual import chirp_shape
from experiments.pamf_lora_main.w24_r31_fixed_dose import redirect_edit
from experiments.pamf_lora_main.w24_r31_direction_metric import Start
from experiments.pamf_lora_main.w24_r31_local_signature import correlation_rows, local_refinement, readout, signature_space
from experiments.pamf_lora_main.w24_r31_native_transfer import realize_edit
from experiments.pamf_lora_main import w24_r31_physical_direction_fit as fitter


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


def test_zero_local_update_retains_legacy_and_loss_provides_a_gradient():
    torch.manual_seed(196)
    base, signal, anchor = (torch.randn(2, 8192, dtype=torch.complex64) for _ in range(3))
    carrier = torch.polar(torch.ones_like(base.real), base.real).reshape(2, 8, 1024)
    active = torch.tensor([True, False])
    radius = torch.tensor([.5, .5], dtype=torch.float64)
    old = torch.zeros_like(base)
    origin = realize_edit(.003 * signal, base, old, radius, active)
    nominal = realize_edit(.003 * anchor, base, old, radius, active)
    legacy = redirect_edit(.015 * signal, origin, nominal, base, old, radius, active)
    space = signature_space(base + legacy, carrier, base, delayed=True)
    inputs = signal, anchor, base, old, radius, active
    delta = torch.zeros_like(signal, requires_grad=True)
    endpoint = local_refinement(space, legacy, delta, inputs, nominal, origin, fraction=1.)
    torch.testing.assert_close(endpoint, legacy, atol=0., rtol=0.)
    target = space.project(.002 * anchor)
    residual = space.project(endpoint - legacy) - target
    gradient, = torch.autograd.grad(residual.abs().square().sum(), delta)
    assert gradient.isfinite().all() and gradient[0].count_nonzero()
    torch.testing.assert_close(space.project(gradient), gradient, atol=2e-6, rtol=2e-5)


def test_randomly_sampled_cache_retains_each_packets_chirp_bases(monkeypatch):
    torch.manual_seed(196)
    monkeypatch.setattr(fitter, 'DEVICE', 'cpu')
    base, primary, redraw = (torch.randn(3, 8192, dtype=torch.complex64) for _ in range(3))
    carrier = torch.ones(3, 8, 1024, dtype=torch.complex64)
    sigma = torch.ones(3, 1, 1)
    old = torch.zeros_like(base)
    radius = torch.ones(3, dtype=torch.float64)
    active = torch.ones(3, dtype=torch.bool)
    origin = torch.zeros_like(base)
    nominal = realize_edit(.002 * primary, base, old, radius, active)
    exact = .001 * redraw

    def example(raw, reference):
        return (raw, base, base, old, radius, active), reference, nominal, None, torch.ones(3, 1)

    def posterior(prior, inputs, current, point):
        legacy = redirect_edit(inputs[0], point, current, *inputs[2:])
        return Start(torch.zeros_like(legacy), legacy, carrier, sigma)

    model = SimpleNamespace(head=None, parent=SimpleNamespace(head=SimpleNamespace(
        details=lambda *inputs: SimpleNamespace(edit=nominal, origin=origin))))
    metric = SimpleNamespace(project=lambda target, initial, *args, **kwargs: initial)
    monkeypatch.setattr(fitter, 'starting_state', posterior)
    cache = fitter.prepare_views(example, model, metric, primary, exact, redraw)
    before = fitter.unpack(cache)
    selected = torch.tensor([2, 0])
    after = fitter.unpack(tuple(column[selected] for column in cache))
    shape = (3, 2, 8, 2, 1024)
    wanted = before[-2].gain.reshape(shape)[selected].flatten(0, 2)
    torch.testing.assert_close(after[-2].gain, wanted, atol=0., rtol=0.)
    actual = after[-2].project(after[0][0])
    expected = before[-2].project(before[0][0]).unflatten(0, (3, 2))[selected].flatten(0, 1)
    torch.testing.assert_close(actual, expected)
