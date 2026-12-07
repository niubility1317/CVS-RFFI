import pytest
import torch

from experiments.pamf_lora_main.r168_inband_structure import (
    PROTOCOL, directions, fit_referenced_edit, remove_projection, shared_reference,
)


@pytest.mark.parametrize("side,length", [("lora", 8192), ("wisig", 256)])
def test_cross_fitted_repeats_provide_useful_bounded_directions(side, length):
    rng = torch.Generator().manual_seed(83)
    count, period, _ = PROTOCOL[side]
    core = torch.randn(period, dtype=torch.complex64, generator=rng)
    phases = torch.exp(.25j * torch.arange(count))
    train = (phases[:, None] * core[None]).flatten()
    tail = torch.randn(length-len(train), dtype=train.dtype, generator=rng)
    z = torch.cat((train, tail))[None]
    y = z + .15 * torch.randn(z.shape, dtype=z.dtype, generator=rng)
    _, taper, confidence = shared_reference(y, side)
    assert taper.shape == y.shape and confidence.max() > .5
    keep = y.real.new_ones((1, 32))
    _, protected, _ = directions(y, y, keep, y.real.new_zeros((1, 1), dtype=torch.bool), side)
    correction = fit_referenced_edit(y, protected, y-z, side)
    assert correction.dtype == y.dtype and correction.shape == y.shape
    assert (y-correction-z).abs().square().mean() < (y-z).abs().square().mean()
    assert torch.count_nonzero(correction[:, count*period:]) == 0
    assert correction.abs().square().mean() <= .25**2*y.abs().square().mean()+1e-7
    assert torch.count_nonzero(fit_referenced_edit(y, protected, torch.zeros_like(y), side)) == 0


def test_projection_guards_shared_complex_component():
    atom = torch.randn(2, 3, 20, dtype=torch.complex64)
    noise_like = torch.randn_like(atom)
    edit = remove_projection(noise_like+(.8+.4j)*atom, atom)
    torch.testing.assert_close((atom.conj()*edit).sum(-1), torch.zeros_like(atom[..., 0]), atol=2e-5, rtol=0.)


def test_zero_short_packet_has_no_matches_or_edits():
    y = torch.zeros(2, 256, dtype=torch.complex64)
    reference, taper, confidence = shared_reference(y, "wisig")
    assert torch.isfinite(reference).all()
    assert torch.count_nonzero(taper) == torch.count_nonzero(confidence) == 0
