import torch
import pytest

from experiments.pamf_lora_main.shared_fullfusion_run import bound_prior


def test_registered_prior_limit_is_applied_per_packet():
    reference = torch.ones(2, 256, dtype=torch.complex64)
    physical = torch.stack((torch.full((256,), 1.1), torch.full((256,), 3.))).to(torch.complex64)
    result = bound_prior(reference, physical, cap=.25)
    torch.testing.assert_close(result[0], physical[0])
    torch.testing.assert_close(result[1], torch.full((256,), 1.25, dtype=torch.complex64))


def test_invalid_prior_limit_rejected():
    x = torch.ones(1, 256, dtype=torch.complex64)
    with pytest.raises(ValueError):
        bound_prior(x, x, cap=0.)
