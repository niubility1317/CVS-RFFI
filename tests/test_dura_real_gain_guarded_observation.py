import torch

from experiments.pamf_lora_main.dura_real_gain_guarded_observation import (
    CleanReadout,
    pair_margin_loss,
)


def test_margin_corrects_the_confusing_direction_in_the_worse_source_view():
    teacher = torch.tensor([[0.85, 0.13, 0.02]])
    anchor = torch.tensor([[[0., 3., -5.]], [[0., 3., -5.]], [[1., 0., -1.]]])
    logits = torch.tensor([[[[3., 1., -2.]], [[3., 1., -2.]], [[3., 1., -2.]]],
                           [[[3., 1., -2.]], [[0., 3., -2.]], [[3., 1., -2.]]]], requires_grad=True)

    before = pair_margin_loss(logits, teacher, anchor)
    before.backward()
    assert logits.grad[-1, 1, 0, 0] < 0
    assert logits.grad[-1, 1, 0, 1] > 0
    assert not logits.grad[0].any()
    assert not logits.grad[-1, 2].any()

    repaired = logits.detach().clone()
    repaired[-1, 1, 0, 0] += 4.
    assert pair_margin_loss(repaired, teacher, anchor) < before


def test_uniform_soft_teacher_does_not_invent_a_class_order():
    logits = torch.randn(2, 3, 4, 6, requires_grad=True)
    loss = pair_margin_loss(logits, torch.full((4, 6), 1 / 6), torch.randn(3, 4, 6))

    loss.backward()
    assert loss.item() == 0.
    assert not logits.grad.any()


def test_clean_readout_uses_original_iq_only_for_exact_zero_strength():
    received = torch.ones(3, 256, dtype=torch.complex64)
    received[2] *= 3.
    ordinary = received + 1.j
    seen = []

    def cleaner(wave):
        seen.append(wave)
        return wave * 2.

    readout = CleanReadout(cleaner)
    strength = torch.tensor([[0.], [1e-7], [0.]])
    output = readout(received, strength, ordinary)

    torch.testing.assert_close(seen[0], received[[0, 2]])
    torch.testing.assert_close(output[[0, 2]], 2. * received[[0, 2]])
    torch.testing.assert_close(output[1], ordinary[1])
    assert readout(received, torch.ones_like(strength), ordinary) is ordinary
    assert len(seen) == 1


def test_lora_readout_keeps_the_original_anchor_without_a_new_model():
    raw = torch.ones(2, 8192, dtype=torch.complex64)
    ordinary = raw * (1. + 1.j)
    output = CleanReadout(None)(raw, torch.zeros(2, 1), ordinary)
    assert output is ordinary
