import numpy as np

from experiments.pamf_lora_main.unified_phase_feedback_source_probe import matched_counts


def test_source_predicted_labels_track_paired_recognition_changes():
    reference = np.array([0, 1, 1, 0, 2])
    raw = np.array([0, 0, 1, 0, 1])
    restored = np.array([0, 1, 0, 1, 2])
    keep = np.array([True, True, True, False, False])

    assert matched_counts(reference, raw, restored, keep) == dict(
        packets=3, matches=2, recovered=1, lost=1)
