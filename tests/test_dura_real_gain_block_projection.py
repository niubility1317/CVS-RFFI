from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_block_projection import (
    RELATIVE_LIMIT,
    BlockProjectedRecovery,
    accepted_dose,
)
from experiments.pamf_restoration.models import pair


def test_half_constraint_rejects_an_edit_that_improves_the_whole_packet():
    error = torch.tensor([[2, 2, 1, 1]], dtype=torch.complex64)
    update = torch.tensor([[1, 1, -1, -1]], dtype=torch.complex64)
    torch.testing.assert_close(accepted_dose(error, update, blocks=2), torch.zeros(1, 1))
    torch.testing.assert_close(accepted_dose(error, update, blocks=1), torch.ones(1, 1))


def test_active_constraint_and_empty_block_use_the_maximum_feasible_dose():
    error = torch.tensor([[1j, -1j, 1j, -1j]], dtype=torch.complex64)
    update = torch.tensor([[0, 0, 4j, -4j]], dtype=torch.complex64)
    torch.testing.assert_close(accepted_dose(error, update, blocks=2), torch.full((1, 1), .5))


class Packet(nn.Module):
    def forward(self, raw):
        return 1.08 * raw, None


class Action:
    def __call__(self, raw):
        return 0.6 * raw + 0.1 * raw.conj()

    adjoint = __call__


class Estimator(nn.Module):
    def forward(self, received, coarse, *, variance_from_minimum):
        return Action(), received[:, 0, 0].abs() + 1.


class Physical(nn.Module):
    def forward(self, raw):
        return 0.9 * raw, None


@pytest.mark.parametrize('paired', [False, True])
def test_frozen_anchor_native_io_and_projected_bound(paired):
    physical = Physical()
    physical.coarse = nn.Identity()
    physical.estimator = Estimator()
    physical.scale_exponent, physical.variance_from_minimum = 1., False
    original = SimpleNamespace(packet=Packet(), physical=physical)
    model = BlockProjectedRecovery(original, posterior_anchor=paired)
    torch.manual_seed(87)
    raw = torch.randn(2, 256 if paired else 8192, dtype=torch.complex64)
    input_iq = pair(raw) if paired else raw
    expected = (0.9 if paired else 1.08) * input_iq
    torch.testing.assert_close(model(input_iq), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match='native'):
        model(input_iq[..., :-1])

    with torch.no_grad():
        model.gain[-1].bias.copy_(torch.tensor([.9, -.1, .4]))
    output, reference, proposal, residual, change = model.recover(raw)
    dose = accepted_dose(residual, change, blocks=2)
    final_energy = (residual - dose * change).abs().square().unflatten(-1, (2, -1)).sum(-1)
    old_energy = residual.abs().square().unflatten(-1, (2, -1)).sum(-1)
    assert torch.all(final_energy <= old_energy * (1 + 1e-6))
    assert torch.all(proposal.norm(dim=-1) <= (RELATIVE_LIMIT + 1e-6) * reference.norm(dim=-1))
    output.abs().mean().backward()
    assert torch.isfinite(model.gain[-1].bias.grad).all()
