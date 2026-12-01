import pytest
import torch

from experiments.pamf_action_restore.operators import Action, real_dot
from experiments.pamf_lora_main import unified_action_refinement as method


def nominal_action(raw):
    kernel = raw.new_zeros((len(raw), 64))
    kernel[:, 0] = .95+.1j
    kernel[:, 2] = .1-.05j
    return Action(kernel, torch.ones_like(raw), torch.full_like(raw, .08j))


def test_refined_geometry_starts_exact_and_preserves_the_real_adjoint():
    generator = torch.Generator().manual_seed(116)
    raw = torch.randn(2, 256, dtype=torch.complex64, generator=generator)
    clean = torch.randn(2, 256, dtype=torch.complex64, generator=generator)
    variance = torch.full((len(raw),), .2)
    nominal = nominal_action(raw)
    model = method.ActionResidual()
    inputs = (raw, .8*raw, .9*raw, .85*raw, variance, nominal)
    original = model(*inputs)
    for old, new in zip((nominal.kernel, nominal.main, nominal.image),
                        (original.kernel, original.main, original.image), strict=True):
        assert torch.equal(old, new)

    loss = method.source_observation_loss(original, raw, clean, torch.ones_like(variance[:, None]))
    loss.backward()
    assert torch.isfinite(model.field.out.weight.grad).all()
    assert model.field.out.weight.grad.abs().sum() > 0
    assert model.taps.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.taps.bias.fill_(10)
        model.field.out.bias.fill_(10)
    refined = model(*inputs)
    assert ((refined.kernel-nominal.kernel).norm(dim=1) <= method.KERNEL_CAP+1e-6).all()
    assert ((refined.main-nominal.main).abs() <= method.MAIN_CAP+1e-6).all()
    assert ((refined.image-nominal.image).abs() <= method.IMAGE_CAP+1e-6).all()
    torch.testing.assert_close(real_dot(refined(raw), clean), real_dot(raw, refined.adjoint(clean)),
                               atol=5e-6, rtol=2e-5)


@pytest.mark.parametrize(('length', 'dataset'), [(8192, 'lora'), (256, 'wisig')])
def test_action_refinement_preserves_both_native_initial_outputs(length, dataset):
    raw = torch.randn(1, length, dtype=torch.complex64, generator=torch.Generator().manual_seed(53))
    parent = method.wave.UnifiedInheritedFusion()
    model = method.wave.UnifiedCorrectiveMAP(
        parent, 1 if dataset=='lora' else 2, update_factory=method.ActionRefinementUpdate)
    with torch.inference_mode():
        method.wave.parity_smoke(model, raw, dataset)
