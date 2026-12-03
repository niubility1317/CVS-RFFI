import pytest
import torch

from experiments.pamf_lora_main.paired_restoration_generic import generic_pair_views


@pytest.mark.parametrize('width', [256, 8192])
def test_two_independent_views_share_the_same_clean_scale_and_are_seeded(width):
    generator = torch.Generator().manual_seed(81)
    raw = torch.randn((8, width), dtype=torch.complex64, generator=generator)
    first = generic_pair_views(raw, torch.Generator().manual_seed(120))
    repeat = generic_pair_views(raw, torch.Generator().manual_seed(120))
    clean, left, right = first
    assert all(torch.equal(a, b) for a, b in zip(first, repeat, strict=True))
    torch.testing.assert_close(clean.abs().square().mean(-1), torch.ones(8), rtol=1e-5, atol=1e-5)
    assert left.shape == right.shape == clean.shape == raw.shape
    assert not torch.equal(left, right)
    assert torch.isfinite(left).all() and torch.isfinite(right).all()


def test_invalid_packet_grid_is_rejected():
    with pytest.raises(ValueError, match="complex packet"):
        generic_pair_views(torch.ones((2, 256)), torch.Generator().manual_seed(1))
