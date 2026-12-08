"""Independent checks for the source-only signed direction surrogate."""

import torch

from experiments.pamf_lora_main.w24_received_proxy_margin import hard_negatives, proxy_direction, signed_margin_loss


def test_hard_negatives_exclude_self_and_other_receivers():
    query = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [0., 1.]])
    bank = torch.tensor([[1., 0.], [.2, .8], [.9, .1], [.5, .5]])
    receiver = torch.tensor([0, 0, 1, 1])
    same = receiver[:, None] == receiver[None]
    actual = hard_negatives(query, bank, same)
    torch.testing.assert_close(actual, bank[[1, 0, 3, 2]])


def test_signed_loss_penalizes_the_wrong_direction_and_ignores_orthogonal_error():
    class Encoder(torch.nn.Module):
        def forward(self, view):
            values = view.flatten(1)
            return torch.stack((values[:, 0].real, values[:, 1].imag), dim=-1)

    base = torch.zeros(2, 1, 2, dtype=torch.complex64)
    exact = torch.tensor([[[.3+.25j, 0j]], [[-.5-.1j, 0j]]])
    pos = torch.tensor([[1., 0.], [1., 0.]])
    neg = torch.tensor([[0., 0.], [0., 0.]])
    direction = proxy_direction(Encoder(), base, exact, pos, neg)
    torch.testing.assert_close(direction, torch.tensor([[[1.+0j, 0j]], [[1.+0j, 0j]]]))
    orthogonal = torch.tensor([[[.3j, .5+1j]], [[-.1j, -.7+.2j]]])
    torch.testing.assert_close(signed_margin_loss(exact + orthogonal, base, exact, direction), torch.tensor(0.))
    assert signed_margin_loss(-exact, base, exact, direction) > 1
