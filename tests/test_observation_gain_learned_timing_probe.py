import torch

from experiments.pamf_lora_main.observation_gain_learned_timing_probe import timing_summary


def test_timing_summary_reports_gap_against_matched_reference():
    pred = torch.tensor([1., 18., 24.])
    reference = torch.tensor([0., 24., 24.])
    result = timing_summary(pred, reference)
    assert result["n"] == 3
    assert result["predicted_lag_q10_q50_q90"][1] == 18.
    assert result["absolute_gap_q10_q50_q90"][1] == 1.
    assert timing_summary(pred[:0], reference[:0]) == {"n": 0}
