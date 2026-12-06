import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import receive_waveform_c_evaluation as evaluation
from experiments.pamf_lora_main.receive_waveform_c_gain import WithdrawableGain
from experiments.pamf_lora_main.receive_waveform_c_prior import ConstrainedPriorRestorer


def test_identity_controls_use_actual_c_models():
    generator = torch.Generator().manual_seed(41)
    for side, length, models in (
        ("lora", 8192, {"withdraw": WithdrawableGain("withdraw")}),
        ("wisig", 256, {"constrained": ConstrainedPriorRestorer()}),
    ):
        raw = torch.randn(2, length, generator=generator, dtype=torch.complex64)
        assert evaluation.exact_identity(models, side, raw) == 0.


def test_wisig_retains_specific_previous_repairs():
    front = np.array([0, 0, 0, 1, 1, 1], dtype=bool)
    free = np.array([1, 1, 0, 0, 0, 1], dtype=bool)
    new = np.array([1, 0, 1, 1, 0, 0], dtype=bool)
    assert evaluation.retain_repairs(front, free, new) == dict(
        free_repairs=2, retained_repairs=1, new_repairs=1, free_harms=2, prevented_harms=1, new_harms=1)


def test_c_scorer_waits_for_joint_freeze(tmp_path, monkeypatch):
    evaluation.write(tmp_path / "state.json", {"status": "RUNNING"})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="both C prediction"):
        evaluation.score({}, tmp_path, tmp_path)
