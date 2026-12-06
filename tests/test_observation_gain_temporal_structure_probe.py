import pytest
import torch
from experiments.pamf_lora_main.observation_gain_temporal_structure_probe import temporal_errors
from experiments.pamf_lora_main.observation_gain_train import temporal_bilinear_error


@pytest.mark.parametrize('length',[256,8192])
def test_per_packet_temporal_error_matches_training_reduction(length):
    torch.manual_seed(27)
    ref=torch.randn(4,length,dtype=torch.complex64);pred=.8*ref+.2*torch.randn_like(ref)
    result=temporal_errors(pred,ref)
    assert result.shape==(4,) and result.isfinite().all()
    torch.testing.assert_close(result.mean(),temporal_bilinear_error(pred,ref))
    torch.testing.assert_close(temporal_errors(ref,ref),torch.zeros(4))


def test_temporal_error_rejects_wrong_shapes():
    with pytest.raises(ValueError):
        temporal_errors(torch.ones(2,256,dtype=torch.complex64),torch.ones(2,128,dtype=torch.complex64))
