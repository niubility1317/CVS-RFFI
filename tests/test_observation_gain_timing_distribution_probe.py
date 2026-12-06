import torch

from experiments.pamf_lora_main.observation_gain_timing_distribution_probe import packet_metrics


def test_bounded_timing_search_identifies_same_packet_shift():
    torch.manual_seed(64)
    clean = torch.complex(torch.randn(3, 256), torch.randn(3, 256))
    observed = (1.7j * clean).roll(13, -1)
    metrics = packet_metrics(clean, observed)
    torch.testing.assert_close(metrics[:, 0], torch.full((3,), 1.7))
    torch.testing.assert_close(metrics[:, 3], torch.ones(3), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(metrics[:, 4], torch.full((3,), 13.))
    torch.testing.assert_close(metrics[:, 6], metrics[:, 5] * 1.7)
