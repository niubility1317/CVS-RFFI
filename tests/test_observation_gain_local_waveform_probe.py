import torch

from experiments.pamf_lora_main.observation_gain_local_waveform_probe import local_errors
from experiments.pamf_lora_main.observation_gain_train import local_waveform_error


def test_heldout_packet_errors_match_training_reduction():
    for length in (256, 8192):
        reference = torch.randn(3, length, dtype=torch.complex64)
        reference[:, :128] = 0
        prediction = reference + .2 * torch.randn_like(reference)
        result = local_errors(prediction, reference)
        assert result.shape == (3,) and torch.isfinite(result).all()
        torch.testing.assert_close(result.mean(), local_waveform_error(prediction, reference))
