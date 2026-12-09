import torch

from experiments.pamf_lora_main.w24_r31_multiview_oracle import independent_energy
from experiments.pamf_lora_main.w24_r31_physical_redraw_audit import View, components, physical_errors


class IdentitySpace:
    def project(self, wave):
        return wave


def test_stable_error_estimate_preserves_the_redraw_decomposition():
    stable = torch.tensor([[[1j, 2j]], [[2j, 3j]]])
    single = torch.tensor([[[1., 2.]], [[3., 4.]]], dtype=stable.dtype)
    redraws = torch.stack((stable + single, stable - single, stable - 3. * single, stable + 3. * single))
    left, right, common, private = components(stable + single, redraws)
    torch.testing.assert_close(common, stable)
    torch.testing.assert_close(private, single)
    total, repeatable, current, cross = independent_energy(stable + single, left, right)
    torch.testing.assert_close(total, repeatable + current + cross)
    torch.testing.assert_close(repeatable, stable.abs().square().mean(-1))
    torch.testing.assert_close(current, single.abs().square().mean(-1))

    left, right, _, _ = components(stable + single, torch.stack((stable + single, stable + single)))
    total, repeatable, current, cross = independent_energy(stable + single, left, right)
    torch.testing.assert_close(repeatable, total)
    assert not current.count_nonzero() and not cross.count_nonzero()


def test_redraw_errors_use_each_views_physical_normalization():
    reference_scale = torch.tensor([[2.], [4.]])
    view_scale = torch.tensor([[3.], [1.]])
    physical = torch.tensor([[2j, 3j], [1., 2.]])
    view_error = physical / view_scale
    teacher = torch.ones_like(view_error)
    reference = View((torch.tensor([True, False]),), teacher, teacher, reference_scale, IdentitySpace(), (), teacher)
    view = View((), teacher, teacher, view_scale, IdentitySpace(),
                (teacher, teacher + view_error, teacher + view_error * .5), teacher)
    expected = torch.stack((physical / reference_scale, physical / (2. * reference_scale)))
    expected[:, 1] = 0.
    torch.testing.assert_close(physical_errors(view, reference), expected)
