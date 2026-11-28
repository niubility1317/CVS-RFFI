import torch

from experiments.pamf_lora_main import shared_twinview_run as run
from experiments.pamf_lora_main import shared_twinview_target as pilot
from experiments.pamf_lora_main import shared_fullfusion_target as full
from experiments.pamf_lora_main.w24_native_dura import source_pair


def test_second_source_view_preserves_pair_and_is_reproducible():
    torch.manual_seed(3)
    clean = torch.randn(4, 256, dtype=torch.complex64)
    first = source_pair(clean, torch.Generator().manual_seed(71))
    second = source_pair(clean, torch.Generator().manual_seed(71))
    torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
    torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)
    assert first[0].shape == first[1].shape == clean.shape
    assert torch.isfinite(first[0]).all() and torch.isfinite(first[1]).all()


def test_worker_and_target_bind_two_view_candidate(monkeypatch):
    seen = []
    monkeypatch.setattr(run, 'read', lambda _: {})
    monkeypatch.setattr(run.base, 'fit', lambda rt, dataset, **kw: seen.append(kw))
    run.worker('ignored', 'lora')
    assert seen[0]['second_source_view'] and seen[0]['action_pair_weight'] == .1
    with pilot.target_scope():
        assert full.PARENT == pilot.PARENT and full.candidate is run
