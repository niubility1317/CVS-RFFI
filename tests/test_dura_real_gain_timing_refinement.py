import torch

from experiments.pamf_lora_main.dura_real_gain_timing_refinement import delay_basis, delay_edit, source_delay_target
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_uncertainty_restore.models import weighted_map


class WideLinearAction:
    def __call__(self, value):
        return (.8+.06j) * value + .25 * value.roll(1, dims=-1) + .17j * value.conj()

    def adjoint(self, value):
        return (.8-.06j) * value + .25 * value.roll(-1, dims=-1) + .17j * value.conj()


def test_warm_residual_reuse_matches_two_cg_updates_and_gradients():
    rng = torch.Generator().manual_seed(41)
    y, p, x = torch.randn(3, 3, 64, generator=rng, dtype=torch.complex64)
    p.requires_grad_()
    x.requires_grad_()
    action = WideLinearAction()
    variance = torch.tensor([.1, .2, .4])
    before = weighted_map(action, y, p, variance, steps=2, initial=x)
    after = reused_map(action, p, x, variance[:, None], action.adjoint(y - action(x)))
    torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-5)
    old_gradient = torch.autograd.grad(before.abs().square().mean(), (p, x), retain_graph=True)
    new_gradient = torch.autograd.grad(after.abs().square().mean(), (p, x))
    for old, new in zip(old_gradient, new_gradient, strict=True):
        torch.testing.assert_close(old, new, atol=1e-6, rtol=1e-5)


def test_zero_delay_is_exact_and_the_source_target_is_signed_with_clean_zero():
    rng = torch.Generator().manual_seed(11)
    x = torch.randn(3, 64, generator=rng, dtype=torch.complex64)
    slope, curvature = delay_basis(x)
    torch.testing.assert_close(x + delay_edit(torch.zeros(3), slope, curvature), x, atol=0, rtol=0)
    clean = x + torch.tensor([.15, -.20, .25])[:, None] * slope
    torch.testing.assert_close(source_delay_target(x, slope, clean, 1), torch.tensor([.15, -.20, 0.]))
    delay = torch.zeros(3, requires_grad=True)
    loss = (x + delay_edit(delay, slope, curvature) - clean).abs().square().mean()
    loss.backward()
    assert delay.grad[0] < 0 < delay.grad[1]
