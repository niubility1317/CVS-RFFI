import torch
import pytest

from experiments.pamf_lora_main.shared_confidence_guard import select_signal, select_among
from experiments.pamf_lora_main import shared_confguard_target as pilot
from experiments.pamf_lora_main import shared_multiguard_target as multi_pilot
from experiments.pamf_lora_main import shared_fullfusion_target as full


def test_packet_local_selection_and_anchor_on_tie():
    anchor = torch.tensor([[1 + 0j], [2 + 0j], [3 + 0j]])
    restored = torch.tensor([[4 + 0j], [5 + 0j], [6 + 0j]])
    a = torch.tensor([[2., 0.], [2., 0.], [1., 0.]])
    b = torch.tensor([[3., 0.], [1., 0.], [1., 0.]])
    selected = select_signal(anchor, restored, a, b)
    torch.testing.assert_close(selected[:, 0], torch.tensor([4 + 0j, 2 + 0j, 3 + 0j]))
    torch.testing.assert_close(select_signal(anchor[:1], restored[:1], a[:1], b[:1]), selected[:1])


def test_rejects_invalid_logits():
    z = torch.tensor([[1 + 0j]])
    with pytest.raises(ValueError):
        select_signal(z, z, torch.tensor([[float('nan'), 0.]]), torch.zeros(1, 2))


def test_target_binds_guarded_candidate():
    with pilot.target_scope():
        assert full.PARENT == pilot.PARENT and full.candidate is pilot.candidate
        assert full.candidate.CONFIDENCE_GUARD


def test_multi_selection_uses_each_packet_and_first_choice_on_tie():
    signals = [torch.tensor([[1 + 0j], [2 + 0j]]), torch.tensor([[3 + 0j], [4 + 0j]]),
               torch.tensor([[5 + 0j], [6 + 0j]])]
    logits = [torch.tensor([[2., 0.], [1., 0.]]), torch.tensor([[2., 0.], [3., 0.]]),
              torch.tensor([[1., 0.], [2., 0.]])]
    selected = select_among(signals, logits)
    torch.testing.assert_close(selected[:, 0], torch.tensor([1 + 0j, 4 + 0j]))
    torch.testing.assert_close(select_among([s[:1] for s in signals], [v[:1] for v in logits]), selected[:1])


def test_target_binds_multiguard_candidate():
    with multi_pilot.target_scope():
        assert full.PARENT == multi_pilot.PARENT and full.candidate is multi_pilot.candidate
        assert full.candidate.MULTI_GUARD
