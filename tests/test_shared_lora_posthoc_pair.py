from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.pamf_lora_main import shared_lora_posthoc_pair as pair


def test_gpu_visible_rejected_before_any_prediction_or_truth_access(monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    with patch.object(pair, 'validate_frozen') as validate:
        with pytest.raises(ValueError, match='CPU-only'):
            pair.compare(*(Path('unused') for _ in range(7)))
        validate.assert_not_called()


def test_validation_restores_candidate_identity_on_failure():
    original = pair.scoring.formal.PARENT
    with patch.object(pair.scoring, 'validate_local', side_effect=ValueError('not frozen')):
        with pytest.raises(ValueError, match='not frozen'):
            pair.validate_frozen(Path('unused'), pair.SCRATCH)
    assert pair.scoring.formal.PARENT == original


def test_existing_output_rejected_before_data_access(monkeypatch, tmp_path):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    with patch.object(pair, 'validate_frozen') as validate:
        with pytest.raises(FileExistsError):
            pair.compare(*(Path('unused') for _ in range(6)), tmp_path)
        validate.assert_not_called()
