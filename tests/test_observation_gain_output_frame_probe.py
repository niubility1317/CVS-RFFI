import json

import numpy as np
import pytest

from experiments.pamf_lora_main import observation_gain_output_frame_probe as probe
from experiments.pamf_lora_main import unified_inherited_v_truth as truth_module


def test_truth_side_waits_for_both_predictions_and_counts_paired_changes(tmp_path, monkeypatch):
    for side in ("lora", "wisig"):
        (tmp_path / side).mkdir()
    ids = np.arange(600)
    rx = np.repeat(np.arange(5), 120)
    day = np.zeros(600, dtype=int)
    decisions = np.zeros((3, 2, 2, 600), dtype=int)
    decisions[:, 0, 1, 0] = 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(probe, "spec", lambda _: ({}, tmp_path, tmp_path))
    monkeypatch.setattr(probe, "frozen", lambda *args: (ids, rx, day, decisions))
    monkeypatch.setattr(truth_module, "source_truth", lambda *args: np.zeros(600, dtype=int))
    (tmp_path / "state.json").write_text('{"status":"RUNNING"}', encoding="utf-8")
    with pytest.raises(ValueError, match="follow both"):
        probe.score(tmp_path / "runtime.json")
    (tmp_path / "state.json").write_text('{"status":"PREDICTIONS_FROZEN"}', encoding="utf-8")
    probe.score(tmp_path / "runtime.json")
    for side in ("lora", "wisig"):
        result = json.loads((tmp_path / side / "source-scores.json").read_text())
        assert result["truth_last"] and result["target_reads"] == 0
        assert result["results"]["spec1"]["clean"]["harmed"] == 1
        assert result["results"]["spec1"]["hard"]["harmed"] == 2
