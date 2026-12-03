import numpy as np
import pytest

from experiments.pamf_lora_main.dura_real_gain_formal_score import VIEWS
from experiments.pamf_lora_main.paired_restoration_score import frozen_predictions, summarize


def test_incomplete_row_is_rejected_before_any_truth_is_requested(tmp_path):
    (tmp_path / 'predictions-frozen.json').write_text(
        '{"status":"RUNNING","dataset":"wisig","method":"gain","views":[],"target_truth_read":false}',
        encoding='utf-8')
    with pytest.raises(ValueError, match='truth-blind frozen'):
        frozen_predictions(tmp_path, 'wisig', 'gain')


def test_summary_reports_correct_scene_macro_f1_and_group_counts():
    labels = np.array([0, 0, 1, 1])
    estimates = np.tile(np.array([0, 1, 1, 1]), (len(VIEWS), 1))
    result = summarize(estimates, labels, {'receiver': np.array(['a', 'a', 'b', 'b'])}, 2)
    assert result['accuracy']['clean'] == .75
    assert result['six_accuracy'] == .75
    assert result['macro_f1']['clean'] == pytest.approx((2 / 3 + 4 / 5) / 2)
    assert result['groups']['receiver']['a']['correct']['clean'] == 1
