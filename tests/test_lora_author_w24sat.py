import numpy as np
import pytest
import torch
from torch.nn import functional as F


def test_scene_assignment_is_the_w24_two_draw_recipe():
    from experiments.pamf_lora_main.ra_author_w24sat import scene_slots

    for draw in (0, 1):
        observed = scene_slots(2800, draw)
        expected = np.random.default_rng([2026112548, draw]).permutation(np.arange(2800) % 6)
        np.testing.assert_array_equal(observed, expected)
        assert np.bincount(observed, minlength=6).max() - np.bincount(observed, minlength=6).min() <= 1
    assert not np.array_equal(scene_slots(2800, 0), scene_slots(2800, 1))


def test_satellite_ce_uses_original_labels_and_half_weight(monkeypatch):
    from experiments.pamf_lora_main import ra_author_pl as base

    class Model(torch.nn.Module):
        def forward(self, x, return_rx=False):
            assert not return_rx
            return x

    logits = torch.tensor([[2.0, 0.5], [0.0, 1.5]], requires_grad=True)
    monkeypatch.setattr(base, 'author_spectrogram', lambda x: x)
    loss = base.satellite_classification_loss(Model(), logits, torch.tensor([0, 1]))
    torch.testing.assert_close(loss, 0.5 * F.cross_entropy(logits, torch.tensor([0, 1]), label_smoothing=0.01))
    loss.backward()
    assert torch.count_nonzero(logits.grad).item() > 0


def test_satellite_cache_requires_two_aligned_labeled_source_draws(tmp_path):
    from experiments.pamf_lora_main.ra_author_pl import load_satellite_cache

    wrong = tmp_path / 'wrong.npy'
    np.save(wrong, np.zeros((2, 4, 8192), dtype=np.float32))
    with pytest.raises(ValueError, match='satellite'):
        load_satellite_cache(wrong, 4)
