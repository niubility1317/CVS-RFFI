import torch
from torch import nn

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import shared_terminal_prior_gain as method


def test_terminal_gain_preserves_both_native_lengths_and_learns_inside_final_solve():
    for length in (8192, 256):
        generator = torch.Generator().manual_seed(43)
        observed = torch.randn(2, length, dtype=torch.complex64, generator=generator)
        coarse = observed*.75
        middle = coarse*(1+.2j)
        scale = torch.full((2, 1), 2.)
        variance = torch.full((2,), .25)
        kernel = torch.tensor([[1., .14-.04j]], dtype=observed.dtype).expand(len(observed), -1)
        action = Action(kernel, torch.ones_like(observed), torch.full_like(observed, .12j))
        prior = nn.Conv1d(9, 2, 1).eval().requires_grad_(False)
        with torch.no_grad():
            frozen_prior = method.r17.prior(prior, observed, coarse, middle, variance, action)
            original = method.r17.solve(observed, middle, frozen_prior, variance, action)
        anchor = original*scale*(.83+.12j)

        def prepare(received, *, include_terminal_prior):
            assert include_terminal_prior
            return anchor, received/scale, scale, coarse, middle, frozen_prior, original, anchor/scale, variance, action

        terms = method.encode(observed*scale, prepare)
        model = method.TerminalPriorGain(prior)
        without_gain, initial = model(*terms, include_diagnostic=True)
        assert initial.shape==observed.shape and initial.dtype==observed.dtype
        assert torch.equal(initial, anchor) and torch.equal(without_gain, anchor)
        (initial-observed*scale).abs().square().mean().backward()
        assert model.prior.weight.grad.abs().sum()>0
        assert model.gain[-1].weight.grad.abs().sum()>0
        assert prior.weight.grad is None
        assert method.fixed_proof('lora' if length==8192 else 'wisig')['native_length']==length

        with torch.no_grad():
            model.gain[-1].bias.fill_(.2)
            no_gain, with_gain = model(*terms, include_diagnostic=True)
        assert torch.equal(no_gain, anchor)
        assert not torch.equal(with_gain, no_gain)
