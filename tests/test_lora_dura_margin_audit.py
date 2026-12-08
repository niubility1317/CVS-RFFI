"""Check matched LoRa counterfactuals before running the frozen W24 head."""

import torch

from experiments.pamf_lora_main.w24_dura_margin_audit import (
    audited_windows, margin_direction, project_margin,
)


def test_margin_decomposition_preserves_swapped_components_and_matched_energy():
    torch.manual_seed(80)
    a, e, l, g = torch.randn(4, 2, 2, 6)
    a, e, l, g = (x.unsqueeze(0) for x in (a, e, l, g))
    g = g / g.flatten(1).norm(dim=-1)[:, None, None, None]
    exact_parallel = project_margin(e, g)
    learned_parallel = project_margin(l, g)
    sensitive, null, matched, keep, discard, fixed_sensitive, fixed_null = audited_windows(a, a + e, a + l, g)
    torch.testing.assert_close(sensitive - a + null - a, e)
    torch.testing.assert_close(keep - a + discard - a, l)
    torch.testing.assert_close(project_margin(null - a, g), torch.zeros_like(a))
    torch.testing.assert_close((matched - a).flatten(1).norm(dim=-1),
                               (sensitive - a).flatten(1).norm(dim=-1))
    torch.testing.assert_close(project_margin(fixed_sensitive - a, g), exact_parallel)
    torch.testing.assert_close(project_margin(fixed_null - a, g), learned_parallel)
    torch.testing.assert_close(fixed_sensitive + fixed_null, 2 * a + l + e)
    quiet = audited_windows(a, a, a, g)
    assert all(torch.equal(value, a) for value in quiet)


def test_margin_direction_uses_precise_prediction_and_nonmatching_rival():
    class Head(torch.nn.Module):
        def forward(self, wave):
            x, y = wave.flatten(1).unbind(-1)
            return (torch.stack((x, y, -x-y), dim=1),)

    base = torch.tensor([[[[2., 1.]]], [[[1., 2.]]]])
    exact = torch.tensor([[[[3., 1.]]], [[[3., 1.]]]])
    direction, teacher, rival = margin_direction(Head(), base, exact)
    assert teacher.tolist() == [0, 0] and rival.tolist() == [1, 1]
    unit = torch.tensor([1., -1.]).div(2**.5)
    torch.testing.assert_close(direction.flatten(1), unit.expand(2, 2))
