from pathlib import Path

import pytest

from experiments.pamf_lora_main import observation_gain_clean_source as source


def rt_and_parent(tmp_path, monkeypatch):
    project = tmp_path / "project"
    parent = project / "runs" / source.SIGNAL_GUARD_RUN
    for side, arms in (("wisig", ("signal_matched_rms", "signal_projected")), ("lora", ("signal_matched_rms",))):
        for arm in arms:
            (parent / side / arm).mkdir(parents=True)
    original = {"run_id": source.SIGNAL_GUARD_RUN, "code_commit": "frozen-original"}
    recovered = {"run_id": source.SIGNAL_GUARD_RECOVERY_RUN, "project": str(project),
                 "code_commit": "new-commit", "gpus": {"wisig": [5]}}
    monkeypatch.setattr(source, "signal_guard_parent", lambda target: (original, parent, {}))
    return recovered, original, parent, project


def test_recovery_reuses_only_the_original_wisig_control_weights(tmp_path, monkeypatch):
    rt, _, parent, project = rt_and_parent(tmp_path, monkeypatch)
    root = project / "runs" / source.SIGNAL_GUARD_RECOVERY_RUN
    assert source.fitted_arm(root, "wisig", "signal_matched_rms", rt) == (
        parent / "wisig" / "signal_matched_rms", "frozen-original")
    assert source.fitted_arm(root, "wisig", "signal_projected", rt) == (
        root / "wisig" / "signal_projected", "new-commit")


def test_recovery_runs_only_missing_fit_and_scores_after_both_frozen_sources(tmp_path, monkeypatch):
    rt, orig, parent, project = rt_and_parent(tmp_path, monkeypatch)
    root = project / "runs" / source.SIGNAL_GUARD_RECOVERY_RUN
    source.atomic(parent / "state.json", {"status": "TECHNICAL_FAILURE"})
    source.atomic(parent / "wisig" / "signal_matched_rms" / "fit.json", {"status": "WEIGHTS_FROZEN"})
    source.atomic(parent / "lora" / "prediction.json", {"status": "PREDICTIONS_FROZEN"})
    seen = []

    def child(location, runtime, stage, side=None, arm=None, gpu=None):
        assert location == root
        order = (stage, side, arm, gpu)
        seen.append(order)
        if stage == "score":
            assert seen[-3:-1] == [("frozen", "lora", orig["run_id"]), ("frozen", "wisig", rt["run_id"])]
            assert source.read(root / "state.json")["status"] == "PREDICTIONS_FROZEN"
            for key in ("lora", "wisig"):
                source.atomic(root / key / "source-scores.json", {"results": {
                    name: {"passed": False} for name in source.TRIALS[rt["run_id"]]
                }})

    def frozen(contract, data_project, location, config, side):
        assert location == (parent if side == "lora" else root)
        seen.append(("frozen", side, contract["run_id"]))

    monkeypatch.setattr(source, "child", child)
    monkeypatch.setattr(source, "frozen", frozen)
    source.dispatch_signal_guard_recovery(Path("runtime.json"), rt, project, root, {})
    assert seen[:3] == [("prepare", "wisig", None, 5), ("train", "wisig", "signal_projected", 5),
                        ("predict", "wisig", None, 5)]
    assert source.read(root / "state.json") == {"status": "SOURCE_SCORED", "advance": [], "target_reads": 0,
                                               "truth_last": True, "reused_parent": source.SIGNAL_GUARD_RUN}


def test_recovery_rejects_an_already_started_projected_row(tmp_path, monkeypatch):
    rt, _, parent, project = rt_and_parent(tmp_path, monkeypatch)
    root = project / "runs" / source.SIGNAL_GUARD_RECOVERY_RUN
    (parent / "wisig" / "signal_projected" / "train.log").write_text("started", encoding="utf8")
    with pytest.raises(ValueError, match="already started"):
        source.dispatch_signal_guard_recovery(Path("runtime.json"), rt, project, root, {})
    assert not root.exists()
