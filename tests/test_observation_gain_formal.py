from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_lora_main import observation_gain_formal as run
from experiments.pamf_lora_main.shared_jointfailure_formal_score import require_all_frozen
from experiments.pamf_lora_main.w24_native_full import TARGET


def test_formal_shards_cover_each_side_once():
    lora = [rx for side, _, members in run.PARTS.values() if side == "lora" for rx in members]
    wisig = [split for side, _, members in run.PARTS.values() if side == "wisig" for split in members]
    assert len(lora) == len(set(lora)) == len(TARGET)
    assert set(lora) == set(TARGET)
    assert set(wisig) == {"cross_rx", "cross_both"}
    assert len(wisig) == len(set(wisig))
    gpus = [gpu for _, gpu, _ in run.PARTS.values()]
    assert len(gpus) == len(set(gpus))


def test_prediction_identity_restores_existing_bindings():
    original = (run.prediction.RUN, run.prediction.source_run.RUN, run.prediction.load_candidate)
    with run.prediction_identity():
        assert run.prediction.RUN == run.RUN
        assert run.prediction.source_run.RUN == run.SOURCE
        assert run.prediction.load_candidate is run.load_candidate
    assert (run.prediction.RUN, run.prediction.source_run.RUN, run.prediction.load_candidate) == original


def test_truth_remains_closed_until_all_prediction_matrices_are_frozen(tmp_path):
    with pytest.raises(ValueError, match="both datasets"):
        require_all_frozen(tmp_path)
    (tmp_path / "state.json").write_text('{"status":"CANDIDATE_PREDICTING","target_truth_read":false}')
    with pytest.raises(ValueError, match="both datasets"):
        require_all_frozen(tmp_path)
    (tmp_path / "state.json").write_text('{"status":"ALL_FORMAL_PREDICTIONS_FROZEN","target_truth_read":false}')
    require_all_frozen(tmp_path)
