import pytest
import torch
from torch import nn

from experiments.pamf_action_restore.operators import Action, real_dot
from experiments.pamf_lora_main import shared_crossfit_action as method
from experiments.pamf_lora_main import shared_gain_subspace_score as scorer


def real_linear_action(wave):
    kernel = torch.tensor([[.9, .11-.08j]], dtype=wave.dtype).expand(len(wave), -1)
    return Action(kernel, torch.ones_like(wave), torch.full_like(wave, .1j))


def test_heldout_block_does_not_fit_its_own_residual():
    rng = torch.Generator().manual_seed(15)
    predicted = torch.randn((2, 256), dtype=torch.complex64, generator=rng)
    observed = (1.2+.12j)*predicted
    variance = torch.full((2,), .04)
    original, _ = method.leave_one_transfer(predicted, observed, variance)
    modified = observed.clone().unflatten(-1, (8, 32))
    modified[:, 3] *= 1.7-.2j
    adjusted, _ = method.leave_one_transfer(predicted, modified.flatten(-2), variance)
    torch.testing.assert_close(adjusted[:, 3], original[:, 3], atol=2e-6, rtol=2e-6)
    assert (adjusted[:, 0]-original[:, 0]).abs().max() > .03
    assert adjusted.abs().max() <= .500001


def test_modified_real_linear_action_has_the_true_adjoint():
    rng = torch.Generator().manual_seed(25)
    x = torch.randn((2, 256), dtype=torch.complex64, generator=rng)
    y = torch.randn((2, 256), dtype=torch.complex64, generator=rng)
    increment = .12*method.block_spectrum(y)
    action = method.BlockAction(real_linear_action(x), increment)
    torch.testing.assert_close(real_dot(action(x), y), real_dot(x, action.adjoint(y)), atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize('length', [8192, 256])
def test_unchanged_action_has_exact_native_anchor_and_nonzero_physically_routed_gradient(length):
    rng = torch.Generator().manual_seed(29)
    observed = torch.randn((1, length), dtype=torch.complex64, generator=rng)
    coarse = .75*observed
    scale = torch.ones((1, 1))
    variance = torch.full((1,), .3)
    action = real_linear_action(observed)
    cores = [nn.Conv1d(9, 2, 1).eval().requires_grad_(False) for _ in range(3)]
    warm = method.r17.stage(cores[0], observed, coarse, coarse, variance, action)
    second = method.r17.stage(cores[1], observed, coarse, warm, variance, action)
    original = method.r17.stage(cores[2], observed, coarse, second, variance, action)
    anchor = real = .9*observed

    def prepare(packet):
        return anchor, packet, scale, coarse, warm, original, real, variance, action

    model = method.ActionGain()
    terms = method.encode(observed, prepare)
    first, final, _ = model(cores, *terms)
    assert final.dtype == observed.dtype and final.shape == observed.shape
    assert torch.equal(first, anchor) and torch.equal(final, anchor)
    (final-observed).abs().square().mean().backward()
    assert model.gain[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for core in cores for p in core.parameters())


def test_score_gate_rejects_a_mismatched_unfrozen_handle(tmp_path):
    method.write(tmp_path/'state.json', dict(status=method.base.COMPLETE, run_id=method.prior_screen.RUN,
                                             target_truth_read=False, datasets=['lora','wisig'],
                                             views=list(method.base.VIEWS)))
    with pytest.raises(ValueError, match='Both blind matrices must freeze'):
        scorer.frozen_pair(tmp_path, method.PANEL)
