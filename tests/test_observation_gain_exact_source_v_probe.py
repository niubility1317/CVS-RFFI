import numpy as np
import pytest

from leo_practical import channel
from experiments.pamf_lora_main.lora_native_channel import native_full_view
from experiments.pamf_lora_main.observation_gain_exact_source_v_probe import (
    LORA_NAMESPACE, replay_lora, replay_wisig, split_received,
)
from experiments.pamf_reception_restore.data import shared_pair


def test_lora_replay_uses_full_native_validation_context():
    rng = np.random.default_rng(100)
    clean = (rng.normal(size=8192) + 1j * rng.normal(size=8192)).astype(np.complex64)
    scene = 'practical_low_urban'
    expected = native_full_view(clean, scene, 'b200_1', 72, LORA_NAMESPACE)
    replayed, signal = replay_lora(clean, 'b200_1', 72, scene)
    np.testing.assert_array_equal(replayed, expected)
    assert signal.shape == expected.shape and not np.array_equal(signal, expected)


def test_wisig_replay_uses_the_original_uncropped_full_view():
    clean = np.random.default_rng(102).normal(size=(2, 256)).astype(np.float32)
    scene = 'practical_low_suburban'
    _, expected, _ = shared_pair(clean, scene, 72, 'rx1:day2:eq1', 2026101901, 0, 2026101902,
                                 'restoration/validation/draw0')
    replayed, signal = replay_wisig(clean[0] + 1j * clean[1], 1, 2, 72, scene, channel)
    np.testing.assert_array_equal(replayed, expected[0] + 1j * expected[1])
    assert signal.shape == replayed.shape and not np.array_equal(signal, replayed)


def test_noise_counterfactual_rejects_nonmatching_observation():
    trace = {'pre_agc_signal': np.ones(5, dtype=np.complex64), 'pre_agc_noise': np.zeros(5)}
    with pytest.raises(ValueError, match='replay'):
        split_received(np.zeros(5, dtype=np.complex64), {'agc_gain_db': 0.}, trace)
