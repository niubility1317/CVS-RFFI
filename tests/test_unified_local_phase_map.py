import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import unified_local_phase_map as method


@pytest.mark.parametrize('length', [256, 8192])
def test_local_phase_preserves_magnitude_and_improves_rotating_alignment(length):
    time = torch.linspace(-1, 1, length)
    wave = torch.randn(2, length, dtype=torch.complex64, generator=torch.Generator().manual_seed(21))
    target = wave*torch.polar(torch.ones_like(time), time*1.4+.25*time.square())
    phase = method.local_phase_to(wave, target)
    global_phase = method.learned.phase_to(wave, target)
    torch.testing.assert_close(phase.abs(), torch.ones_like(phase.real))
    assert (phase*wave-target).abs().square().mean() < .25*(global_phase*wave-target).abs().square().mean()
    torch.testing.assert_close(method.local_phase_to(wave, wave), torch.ones_like(wave))
    assert torch.equal(method.local_phase_to(torch.zeros_like(wave), target), torch.ones_like(wave))


@pytest.mark.parametrize(('length', 'dataset'), [(8192, 'lora'), (256, 'wisig')])
def test_local_coordinates_start_at_the_original_native_anchor(length, dataset):
    raw = torch.randn(1, length, dtype=torch.complex64, generator=torch.Generator().manual_seed(46))
    parent = method.wave.UnifiedInheritedFusion()
    model = method.UnifiedLocalPhaseMAP(parent, 1 if dataset=='lora' else 2)
    with torch.inference_mode():
        method.wave.parity_smoke(model, raw, dataset)


@pytest.mark.parametrize('same_ids', [True, False])
def test_archive_comparisons_match_ids_before_observing_and_keep_row_order(tmp_path, monkeypatch, same_ids):
    panel = method.PANEL
    base = method.base
    ids = np.array([11, 12, 16, 14])
    calls = []
    monkeypatch.setattr(base, 'row_shape', lambda dataset, panel: (4, 4, 2))
    monkeypatch.setattr(base, 'as_complex', torch.from_numpy)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 0)
    inputs = np.zeros((4, 1), dtype=np.complex64)

    def observe(view):
        calls.append(view)
        return inputs

    def classify(value):
        return torch.nn.functional.one_hot(value.real[:, 0].long(), num_classes=4).float()

    controls = np.full((5, 4), 0, dtype=np.int16)
    archived = {}
    for index, name in enumerate(panel.comparisons[:2], start=1):
        archived[name] = {view:np.full(4, index, dtype=np.int16) for view in base.VIEWS}
    for view in base.VIEWS:
        np.save(tmp_path/(view+'.npy'), controls, allow_pickle=False)
    monkeypatch.setattr(base, 'observations', lambda *args, **kwargs: (ids, np.arange(4), tmp_path, observe))
    restore = lambda value: (value+3, value+2)
    args = ({'project':str(tmp_path), 'run_root':str(tmp_path)}, 'lora', panel, restore, classify, inputs[:2])
    archive = ('registered-parent', ids.copy() if same_ids else ids[::-1], archived)
    if not same_ids:
        with pytest.raises(ValueError, match='panel does not match'):
            base.predict_on_panel(*args, archived_comparisons=archive)
        assert not calls
        return
    base.predict_on_panel(*args, archived_comparisons=archive)
    assert calls==list(base.VIEWS)
    with np.load(tmp_path/'lora/predictions.npz', allow_pickle=False) as results:
        for view in base.VIEWS:
            assert results[view].dtype==np.int16
            assert results[view][:, 0].tolist()==[0, 0, 0, 0, 1, 2, 3, 2]
