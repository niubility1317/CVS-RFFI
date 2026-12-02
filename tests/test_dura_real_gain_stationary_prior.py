import torch

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_stationary_prior import (
    SOURCE_COMPENSATION_LIMIT,
    proposal_loss,
    source_prior_target,
)


def make_action(batch, width):
    dtype = torch.complex128
    kernel = torch.tensor([1., .06 - .02j, -.03j], dtype=dtype).repeat(batch, 1)
    return Action(kernel, torch.ones(batch, width, dtype=dtype), torch.full((batch, width), .08j, dtype=dtype))


def test_unclipped_source_center_makes_clean_a_stationary_solution():
    rng = torch.Generator().manual_seed(44)
    clean = torch.randn(3, 31, generator=rng, dtype=torch.complex128, requires_grad=True)
    action = make_action(*clean.shape)
    observed = action(clean) + .02 * torch.randn(clean.shape, generator=rng, dtype=clean.dtype)
    sigma = torch.tensor([.28, .37, .42], dtype=torch.float64)
    target = source_prior_target(clean, observed, action, sigma)
    gradient = action.adjoint(action(clean) - observed) / sigma[:, None] + (clean - target) / SCALE**2
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)
    assert not target.requires_grad


def test_source_center_compensation_respects_relative_budget():
    clean = torch.ones(2, 23, dtype=torch.complex128)
    action = make_action(*clean.shape)
    observed = .2j * clean
    sigma = torch.full((len(clean),), 1e-7, dtype=torch.float64)
    target = source_prior_target(clean, observed, action, sigma)
    torch.testing.assert_close((target - clean).norm(dim=-1),
                               SOURCE_COMPENSATION_LIMIT * clean.norm(dim=-1))


def test_all_three_prior_proposals_get_a_gradient():
    clean = torch.ones(6, 19, dtype=torch.complex64)
    proposals = (torch.tensor([.60, .75, .85])[:, None, None] * clean).requires_grad_()
    loss = proposal_loss(proposals, clean, clean, batch=2)
    loss.backward()
    assert (proposals.grad.abs().sum((1, 2)) > 0).all()
