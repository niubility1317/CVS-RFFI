from threading import Event

import numpy as np
import pytest

from experiments.pamf_lora_main.shared_scratch_formal import combine_controls, predict_lora_view
from experiments.pamf_lora_main import shared_scratch_formal_score as score_module


def test_reuses_exact_control_rows_and_candidate_order():
    controls = np.asarray([[0, 1, 2], [2, 1, 0], [1, 1, 1], [0, 2, 2], [2, 2, 2]], dtype=np.int16)
    candidate = np.asarray([2, 0, 1], dtype=np.int16)
    result = combine_controls(controls, candidate, 3, 3)
    np.testing.assert_array_equal(result[:4], controls[:4])
    np.testing.assert_array_equal(result[4], candidate)


def test_lora_predictions_overlap_simulation_without_changing_batch_order():
    raw = np.arange(10, dtype=np.float32).reshape(10, 1)
    first_batch_started = Event()
    batch_sizes = []

    def channel(_view, _receiver, indexed_packet):
        index, packet = indexed_packet
        if index >= 4 and not first_batch_started.wait(timeout=3):
            raise AssertionError('The first inference batch waited for all simulated packets')
        return packet + index

    def decide(batch):
        batch_sizes.append(len(batch))
        first_batch_started.set()
        return batch[:, 0].astype(np.int16)

    result = predict_lora_view(raw, view='practical_low_urban', receiver='rx',
                               channel=channel, workers=2, decide=decide)
    np.testing.assert_array_equal(result, 2 * np.arange(10))
    assert batch_sizes == [4, 4, 2]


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
