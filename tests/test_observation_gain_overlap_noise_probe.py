import pytest
import torch
from experiments.pamf_lora_main.observation_gain_overlap_noise_probe import noise_errors
from experiments.pamf_lora_main.observation_gain_train import overlap_noise_error


@pytest.mark.parametrize('length',[256,8192])
def test_noise_metrics_use_native_length_and_match_training_overlap_loss(length):
    torch.manual_seed(9)
    signal=torch.randn(4,length,dtype=torch.complex64)
    noise=torch.randn(4,length,dtype=torch.complex64)
    estimate=.3*torch.randn(4,length,dtype=torch.complex64)
    overlap,bands=noise_errors(estimate,noise,signal)
    assert overlap.shape==(4,) and bands.shape==(4,8)
    torch.testing.assert_close(overlap.mean(),overlap_noise_error(estimate,noise,signal))
    perfect,perfect_bands=noise_errors(noise,noise,signal)
    torch.testing.assert_close(perfect,torch.zeros_like(perfect))
    torch.testing.assert_close(perfect_bands,torch.zeros_like(perfect_bands))
    zero,zero_bands=noise_errors(torch.zeros_like(noise),noise,signal)
    torch.testing.assert_close(zero,torch.ones_like(zero))
    torch.testing.assert_close(zero_bands,torch.ones_like(zero_bands))


def test_noise_metrics_reject_mismatched_shapes():
    with pytest.raises(ValueError):
        noise_errors(torch.ones(2,256,dtype=torch.complex64),torch.ones(2,128,dtype=torch.complex64),torch.ones(2,128,dtype=torch.complex64))
