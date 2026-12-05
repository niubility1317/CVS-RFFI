import pytest
import torch

from experiments.pamf_lora_main.observation_gain_distribution_probe import packet_metrics, summaries


def test_metrics_are_invariant_to_global_phase_and_identify_gain():
    torch.manual_seed(6)
    clean = torch.complex(torch.randn(4, 64), torch.randn(4, 64))
    observed = 2.5j * clean
    metrics = packet_metrics(clean, observed)
    torch.testing.assert_close(metrics[:, 0], torch.full((4,), 2.5))
    torch.testing.assert_close(metrics[:, 1:], torch.ones(4, 2))
    assert summaries(metrics)["rms_gain"] == pytest.approx([2.5] * 3)


def test_metrics_reject_unmatched_shapes():
    x = torch.ones(2, 16, dtype=torch.complex64)
    with pytest.raises(ValueError, match="matched"):
        packet_metrics(x, x[:, :-1])
