"""STAR B compact input and paired sampler regression checks."""
from copy import deepcopy
import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import star_b_iq8192_compact as compact
from experiments.star_pamf_practical.schedule import update_inference_ema


def test_real_imag_slot_order_full_packet_and_no_batch_statistics():
    torch.manual_seed(15)
    x = torch.randn(4, 2, 8192)
    raw = compact.encode(x, aligned=False)
    assert raw.shape == (4, 2, 9216)
    torch.testing.assert_close(raw[..., :8192], x, rtol=0, atol=0)
    with pytest.raises(ValueError):
        compact.encode(x[..., :-1], aligned=False)
    changed = x.clone()
    changed[1:] *= 300.
    first = compact.encode(x, aligned=True)
    torch.testing.assert_close(first[0], compact.encode(changed, aligned=True)[0])
    torch.testing.assert_close(first[..., 8192:], raw[..., 8192:])


def test_phase_alignment_cancels_common_phase_and_interchirp_drift():
    torch.manual_seed(14)
    packet = torch.randn(3, 1, 1024, dtype=torch.complex64)
    packet = packet + .1 * torch.randn(3, 8, 1024, dtype=torch.complex64)
    def encode(z):
        return compact.encode(torch.stack([z.real.flatten(1), z.imag.flatten(1)], 1), aligned=True)
    angle = .91 + .17 * torch.arange(8)[None, :, None]
    torch.testing.assert_close(encode(packet), encode(packet * torch.exp(1j * angle)),
                               rtol=.0001, atol=.0001)
    assert torch.isfinite(encode(torch.ones_like(packet))).all()


def test_sampler_preserves_exposure_and_all_cross_receiver_pairs():
    rx, y = np.repeat(np.arange(5), 560), np.tile(np.repeat(np.arange(10), 56), 5)
    sampler = compact.PairedSampler(y, rx, 92001)
    for epoch in (1, 80, 81, 200):
        sampler.set_epoch(epoch)
        indices = np.array(list(sampler)).reshape(175, 16)
        np.testing.assert_array_equal(np.sort(indices.flatten()), np.arange(len(y)))
        assert list(sampler) == indices.flatten().tolist()
        same = y[indices][..., None] == y[indices][:, None, :]
        other = rx[indices][..., None] != rx[indices][:, None, :]
        assert (same & other).sum(2).min() == (same & other).sum(2).max() == 1
    with pytest.raises(ValueError):
        compact.PairedSampler(y[:-1], rx[:-1], 92001)


def test_ema_updates_float_and_integer_buffers_as_before():
    m = torch.nn.BatchNorm1d(4)
    avg = update_inference_ema(None, m, .99)
    original = deepcopy(avg.state_dict())
    m(torch.randn(5, 4))
    update_inference_ema(avg, m, .99)
    for name, tensor in avg.state_dict().items():
        source = m.state_dict()[name]
        expected = original[name].lerp(source, 1 - .99) if tensor.is_floating_point() else source
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
