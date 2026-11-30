import numpy as np
import pytest

from experiments.pamf_lora_main.packet_data import CHIRPS, PACKET_LEN
from experiments.pamf_lora_main.w24_native_full import native_full_view, project_delta, validate_predictions


def test_full_view_compensates_delay_without_transmitting_extra_capture_samples(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    import experiments.pamf_lora_main.w24_native_full_channel as native

    fake_package = ModuleType('leo_practical')
    fake_module = ModuleType('leo_practical.channel')
    monkeypatch.setitem(sys.modules, 'leo_practical', fake_package)
    monkeypatch.setitem(sys.modules, 'leo_practical.channel', fake_module)
    fake_package.channel = fake_module

    delay = 24
    source = np.ones(PACKET_LEN, dtype=np.complex64)

    class MockStream:
        def __init__(self, cfg, seed, receiver):
            assert cfg.fractional_delay_half_length == delay

        def process(self, samples, *, preceding_context):
            assert not preceding_context.any()
            assert np.array_equal(samples[:PACKET_LEN], source)
            assert not samples[PACKET_LEN:].any()
            received = np.concatenate([np.zeros(delay), 2 * samples[:-delay]])
            return received, dict(boundary='provided_context', channel_equalization_applied=False,
                                  numerical_filter_latency_samples=delay)

    fake_module.ChannelStream = MockStream
    fake_module.normalize_input = lambda packet: (packet, 1)
    fake_module.stable_seed = lambda *args: 1
    monkeypatch.setattr(native, 'channel', lambda scene: SimpleNamespace(fractional_delay_half_length=delay))
    monkeypatch.setattr(native, 'hardware', lambda scene, session: None)
    output = native_full_view(source, 'practical_high', 'rx', 0, 'source')
    assert np.array_equal(output, source * 2)


def test_fast_process_render_preserves_native_packets_and_order(tmp_path, monkeypatch):
    from pathlib import Path

    import experiments
    from experiments.pamf_lora_main.data import VIEWS
    from experiments.pamf_lora_main.w24_native_full_channel import render_fast

    rng = np.random.default_rng(17)
    packets = (rng.normal(size=(18, PACKET_LEN)) + 1j*rng.normal(size=(18, PACKET_LEN))).astype(np.complex64)
    tasks = [(packet, VIEWS[i % len(VIEWS)], 'n210_1', 1000+i,
              'target' if i % 2 == 0 else 'shared-source-full-17') for i, packet in enumerate(packets)]
    expected = np.stack([native_full_view(*task) for task in tasks])
    # Source boot puts historical archives first in the parent's import path.
    legacy = tmp_path/'experiments'
    legacy.mkdir()
    (legacy/'__init__.py').write_text('', encoding='utf-8')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(experiments, '__path__', [str(legacy), *experiments.__path__])
    actual = render_fast(iter(tasks), Path(__file__).resolve().parents[1]/'code')
    assert actual.dtype == np.complex64
    np.testing.assert_array_equal(actual, expected)


def test_projected_dura_edit_preserves_w24_edges_and_unobserved_chirps():
    received = np.ones((2, PACKET_LEN), dtype=np.complex64)
    delta = np.ones((2, len(CHIRPS), 2, 256), dtype=np.float32)
    delta[0] = 0
    corrected = project_delta(received, delta)
    assert corrected[0].tobytes() == received[0].tobytes()
    slots = corrected[1].reshape(-1, 1024)
    assert (slots[:, :24] == 1).all() and (slots[:, -24:] == 1).all()
    assert (slots[[0, 7]] == 1).all() and (slots[list(CHIRPS), 512] != 1).all()


def test_recover_casts_original_double_precision_center_windows(monkeypatch):
    import torch
    from experiments.pamf_lora_main import full_dura_detail
    import experiments.pamf_lora_main.w24_native_full as native

    monkeypatch.setattr(native, 'chirp_samples', lambda packet: np.ones((len(CHIRPS), 256), np.complex128))
    monkeypatch.setattr(full_dura_detail, 'half_baseline',
                        lambda *_args: (_args[-1], torch.zeros(1, dtype=torch.bool)))
    monkeypatch.setattr(full_dura_detail, 'extra_correction',
                        lambda model, x, mask: (torch.empty(0, dtype=torch.long), x[:0]))
    packet = np.ones((1, PACKET_LEN), dtype=np.complex64)
    assert all(np.array_equal(wave, packet) for wave in native.recover(packet, (None, None, None), 'cpu'))


def test_scoring_rejects_missing_matrix_before_loading_truth(tmp_path):
    with pytest.raises((FileNotFoundError, ValueError)):
        validate_predictions(tmp_path)


def test_scoring_preserves_existing_class_indices_and_receiver_order(monkeypatch, tmp_path):
    from contextlib import nullcontext
    import zipfile

    from experiments.pamf_lora_main import data
    import experiments.pamf_lora_main.w24_native_full as native

    monkeypatch.setattr(native, 'TARGET', ('test_rx',))
    monkeypatch.setattr(native, 'VIEWS', ('clean', 'practical_high'))
    monkeypatch.setattr(native, 'LIMIT', 3)
    labels = np.array([2, 8, 5], dtype=np.int16)
    expected = labels[data.packet_indices(3, 0)]
    pred = {('test_rx', view, mode): expected for view in native.VIEWS for mode in native.MODES}
    monkeypatch.setattr(native, 'validate_predictions', lambda folder, modes, **_: (pred, {}))
    monkeypatch.setattr(data, 'recording', lambda *args: nullcontext())
    monkeypatch.setattr(data, 'label_ids', lambda capture, limit: labels)
    with zipfile.ZipFile(tmp_path / 'multiple_receiver_test.zip', 'w'):
        pass
    native.score(tmp_path / 'predictions', tmp_path, tmp_path / 'score')
    assert set(native.read(tmp_path / 'score' / 'scores.json')['six_correct'].values()) == {3}
