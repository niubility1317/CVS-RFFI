import torch
from torch import nn

from experiments.pamf_lora_main.w24_r31_task_visible import margin_objective, reader_objective


def test_margin_guard_blocks_damage_only_to_currently_correct_active_packets():
    labels = torch.zeros(4, dtype=torch.long)
    baseline = torch.tensor([[2., 0.], [-2., 0.], [2., 0.], [2., 0.]], requires_grad=True)
    result = torch.tensor([[1., 0.], [-3., 0.], [1.95, 0.], [0., 3.]], requires_grad=True)
    active = torch.tensor([True, True, True, False])
    ce, harm = margin_objective(result, baseline, labels, active)
    torch.testing.assert_close(harm, torch.tensor(.425))
    harm_gradient, before = torch.autograd.grad(harm, (result, baseline), allow_unused=True, retain_graph=True)
    assert before is None
    assert harm_gradient[0, 0] < 0 and harm_gradient[0, 1] > 0
    assert not harm_gradient[1:].count_nonzero()
    ce_gradient, = torch.autograd.grad(ce, result)
    assert ce_gradient[1, 0] < 0 and not ce_gradient[3].count_nonzero()


class FrozenReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8 * 2, 8)

    def forward(self, wave):
        feature = self.linear(wave.mean(-1).flatten(1))
        return feature[:, :2], feature


def test_fixed_reader_backpropagates_to_iq_and_detaches_the_clean_reference():
    rng = torch.Generator().manual_seed(211)
    reader = FrozenReader().eval().requires_grad_(False)
    shape = (4, 8 * 432)
    base = torch.randn(shape, dtype=torch.complex64, generator=rng)
    exact = torch.randn(shape, dtype=torch.complex64, generator=rng, requires_grad=True)
    legacy = torch.randn(shape, dtype=torch.complex64, generator=rng, requires_grad=True)
    edit = torch.randn(shape, dtype=torch.complex64, generator=rng, requires_grad=True)
    def metric(wave):
        return wave.unflatten(-1, (8, 432))

    terms = reader_objective(reader, metric, base, exact, legacy, edit, torch.ones(4, dtype=torch.bool),
                             torch.tensor([0, 1]))
    gradient, clean, before = torch.autograd.grad(sum(terms), (edit, exact, legacy), allow_unused=True)
    assert clean is before is None
    assert gradient.isfinite().all() and gradient[:2].count_nonzero() and gradient[2:].count_nonzero()
