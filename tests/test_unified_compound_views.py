import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import unified_compound_views as method


@pytest.mark.parametrize('length', [256, 8192])
def test_compound_pair_is_reproducible_and_preserves_native_identity_samples(length):
    raw = torch.randn(24, length, dtype=torch.complex64, generator=torch.Generator().manual_seed(91))
    raw[0].zero_()
    a = method.compound_pair(raw, torch.Generator().manual_seed(19))
    b = method.compound_pair(raw, torch.Generator().manual_seed(19))
    clean, received, quiet = a
    assert all(torch.equal(first, second) for first, second in zip(a, b, strict=True))
    assert clean.shape==received.shape==raw.shape and clean.dtype==received.dtype==raw.dtype
    assert torch.isfinite(clean).all() and torch.isfinite(received).all()
    assert quiet.dtype==torch.bool and quiet.any() and (~quiet).any()
    assert torch.equal(clean[quiet], received[quiet])
    valid = (~quiet) & (raw.abs().amax(-1)>0)
    assert ((clean[valid]-received[valid]).abs().amax(-1)>0).all()


def test_new_second_view_preserves_the_fixed_physical_order_contract(monkeypatch):
    monkeypatch.setattr(method, 'DEVICE', 'cpu')
    monkeypatch.setattr(method, 'as_complex', torch.from_numpy)
    packets = np.random.default_rng(51).random((40, 256), dtype=np.float32).astype(np.complex64)
    ids = np.arange(1, 40, 2)
    clean, observed, quiet, selected = method.compound_source_views(
        packets, ids, 'wisig', count=len(ids), seed=7)
    expected = np.random.default_rng(7).choice(ids, len(ids), replace=False)
    assert np.array_equal(selected, expected)
    assert clean.shape==observed.shape==(len(ids), 256)
    assert clean.dtype==observed.dtype==np.complex64
    assert quiet.dtype==np.bool_ and np.array_equal(clean[quiet], observed[quiet])
    order = method.wave.dualview.matching_order(ids, selected)
    assert np.array_equal(selected[order], ids)
