import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import receive_waveform_branch_eval as branch


def test_frontend_and_backend_use_distinct_waveform_references():
    received = torch.full((2, 8), 3., dtype=torch.complex64)
    exact_s = received + 1.
    canonical = received - 1.
    estimates = {stage: exact_s if i < 2 else canonical for i, stage in enumerate(branch.STAGES)}
    metrics = branch.wave_metrics(received, estimates, exact_s, canonical)
    torch.testing.assert_close(metrics[..., 0], torch.zeros((len(branch.STAGES), 2)))
    torch.testing.assert_close(metrics[..., 1], torch.full((len(branch.STAGES), 2), 1. / 3.))


def test_scoring_uses_frontend_endpoint_and_reports_previous_stage_losses():
    truth = np.zeros(12, dtype=np.int64)
    controls = np.ones((len(branch.VIEWS), len(branch.CONTROLS), len(truth)), dtype=np.uint8)
    controls[:, :, :6] = 0
    decisions = np.ones((len(branch.CHECKPOINTS), len(branch.VIEWS), len(branch.STAGES), len(truth)),
                        dtype=np.uint8)
    front = branch.CHECKPOINTS.index(("front", 1280))
    decisions[front, :, branch.STAGES.index("signal")] = 0
    data = dict(rx=np.repeat([0, 1], len(truth) // 2), day=np.zeros(len(truth), dtype=np.int64),
                controls=controls, decisions=decisions)
    policy = dict(bootstrap_seed=3, draws=30, clean_noninferiority_pp=.5, low_view_noninferiority_pp=.5,
                  subgroup_min_packets=2, subgroup_max_drop_pp=5.)
    result = branch.score_matrix(truth, data, policy, classes=2)
    for scene in branch.VIEWS:
        view = result["results"][scene]
        assert view["finals"]["front"]["correct"] == 12
        assert view["finals"]["front"]["stage"] == "signal"
        assert view["checkpoints"]["front/1280"]["p1"]["against_preceding_stage"]["harmed"] == 12
        assert view["checkpoints"]["front/1280"]["x2"]["class_histogram"] == [0, 12]
        assert view["finals"]["front"]["against_raw"]["repaired"] == 6
    assert result["passes"]["front"]
    assert not result["passes"]["frozen"]


def test_cpu_scorer_checks_both_panels_before_reading_truth(tmp_path, monkeypatch):
    from experiments.pamf_lora_main import unified_inherited_v_truth

    branch.write(tmp_path / "state.json", {"status": "PREDICTIONS_FROZEN"})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    labels_read = []

    def read_labels(*args):
        labels_read.append(args)
        raise AssertionError("Truth accessed with an incomplete second panel")

    def fake_frozen(rt, root, side):
        if side == "wisig":
            raise ValueError("Missing second panel")
        return {key: np.zeros(2) for key in ("ids", "rx", "day", "controls")}

    def fake_panel(project, side):
        return *(np.zeros(2) for _ in range(4)), {"source_screen": {}}

    monkeypatch.setattr(branch, "frozen", fake_frozen)
    monkeypatch.setattr(branch.registered, "source_panel", fake_panel)
    monkeypatch.setattr(unified_inherited_v_truth, "source_truth", read_labels)
    with pytest.raises(ValueError, match="Missing second panel"):
        branch.score({}, tmp_path, tmp_path)
    assert not labels_read
