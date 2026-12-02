import torch

from experiments.pamf_action_restore.operators import Action, real_dot
from experiments.pamf_lora_main.dura_real_gain_stage_echo import (
    ECHO_LIMIT,
    EchoAction,
    echo_columns,
    packet_echo,
    reflect_indices,
)


def test_echo_action_adjoint_handles_reflection_and_conjugate_images():
    torch.manual_seed(14)
    shape = (3, 17)
    iq = lambda size: torch.randn(size, dtype=torch.complex128)
    base = Action(iq((3, 4)), iq(shape), iq(shape))
    indices = reflect_indices(shape[-1], torch.device('cpu'))
    coefficients = .08 * iq((3, len(indices)))
    action = EchoAction(base, indices, coefficients)
    left, right = iq(shape), iq(shape)
    torch.testing.assert_close(real_dot(action(left), right), real_dot(left, action.adjoint(right)))
    neutral = EchoAction(base, indices, torch.zeros_like(coefficients))
    torch.testing.assert_close(neutral(left), base(left), atol=0, rtol=0)
    torch.testing.assert_close(neutral.adjoint(right), base.adjoint(right), atol=0, rtol=0)


def test_packet_echo_explains_known_current_packet_observation_with_bounded_taps():
    rng = torch.Generator().manual_seed(22)
    anchor = torch.randn(4, 256, generator=rng, dtype=torch.complex64)
    indices = reflect_indices(anchor.shape[-1], anchor.device)
    dictionary = echo_columns(anchor, indices)
    true_taps = torch.tensor([.03j, -.04, .06j, .1])
    observed = anchor + (dictionary * true_taps).sum(-1)
    fit = packet_echo(observed, anchor, torch.full((len(anchor),), 1e-4),
                      torch.ones(len(anchor), 1, 1), indices)
    new_error = (observed - anchor - (dictionary * fit[:, None, :]).sum(-1)).norm()
    assert new_error < .15 * (observed - anchor).norm()
    extreme = packet_echo(observed, anchor, torch.full((len(anchor),), 1e-4),
                          torch.full((len(anchor), 1, 1), 100.), indices)
    assert (extreme.abs().sum(-1) <= ECHO_LIMIT + 1e-6).all()
