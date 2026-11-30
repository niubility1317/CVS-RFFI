from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from experiments.pamf_lora_main.shared_io_speed_probe import lora_batches
from experiments.pamf_lora_main.shared_scratch_formal import LORA_BATCH, combine_controls
from experiments.pamf_lora_main import shared_scratch_formal_score as score_module


def test_reuses_exact_control_rows_and_candidate_order():
    controls = np.asarray([[0, 1, 2], [2, 1, 0], [1, 1, 1], [0, 2, 2], [2, 2, 2]], dtype=np.int16)
    candidate = np.asarray([2, 0, 1], dtype=np.int16)
    result = combine_controls(controls, candidate, 3, 3)
    np.testing.assert_array_equal(result[:4], controls[:4])
    np.testing.assert_array_equal(result[4], candidate)


def test_prefetched_channel_preserves_physical_indices_and_partial_batch():
    raw = np.arange(23, dtype=np.complex64)[:, None]

    def channel(view, receiver, item):
        assert view == 'practical_low_urban' and receiver == 'b200_2'
        position, packet = item
        return packet + position * 1j

    with ThreadPoolExecutor(max_workers=3) as pool:
        disturbed = list(lora_batches(channel, 'practical_low_urban', 'b200_2', raw, pool))
        clean = list(lora_batches(channel, 'clean', 'b200_2', raw, pool))
    assert [len(batch) for batch in disturbed] == [LORA_BATCH] * 5 + [3]
    np.testing.assert_array_equal(np.concatenate(disturbed), raw * (1 + 1j))
    np.testing.assert_array_equal(np.concatenate(clean), raw)


@pytest.mark.parametrize('candidate', [np.zeros(2, dtype=np.int16), np.zeros(3, dtype=np.int32),
                                        np.full(3, 3, dtype=np.int16)])
def test_rejects_invalid_scratch_predictions(candidate):
    with pytest.raises(ValueError):
        combine_controls(np.zeros((5, 3), dtype=np.int16), candidate, 3, 3)


def test_scorer_checks_truth_boundary_and_restores_parent(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    previous = score_module.scoring.formal.PARENT
    with pytest.raises(ValueError, match='Truth closed'):
        score_module.score('lora', root=tmp_path, dataset=tmp_path, exposure_file=tmp_path, output=tmp_path)
    assert score_module.scoring.formal.PARENT == previous
