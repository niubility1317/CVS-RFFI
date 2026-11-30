import json
from types import SimpleNamespace

import pytest

from experiments.pamf_lora_main import unified_phase_feedback_train as run


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_checkpoint_from_other_arm_is_rejected_before_loading(tmp_path, monkeypatch):
    parent = run.run_id("feedback", "train")
    proof = {
        "status": "SOURCE_FROZEN", "run_id": parent, "code_commit": "commit",
        "dataset": "lora", "seed": run.SEED, "steps": len(run.STAGES) * run.STAGE_STEPS,
        "stage_steps": run.STAGE_STEPS, "stages": list(run.STAGES), "batch": run.BATCH["lora"],
        "architecture": run.UnifiedPhaseFeedback.__name__,
        "feedback": False, "F_reads": 0, "pseudo_labels": False,
        "restoration_teacher": run.EXPERTS["lora"],
        "initialization": "random_restorer_no_restoration_checkpoint",
        "TX_reads": 0, "V_reads": 0, "target_reads": 0, "exact_channel_supervision": False,
    }
    write_json(tmp_path / "runs" / parent / "lora" / "fit.json", proof)

    def unexpected_load(*args, **kwargs):
        pytest.fail("The wrong arm reached torch.load")

    monkeypatch.setattr(run.torch, "load", unexpected_load)
    with pytest.raises(ValueError, match="feedback arm"):
        run.load_frozen_model(tmp_path, "lora", "feedback", "commit")


def test_failed_predictions_do_not_start_truth_scoring(tmp_path, monkeypatch):
    variant = "feedback"
    formal = tmp_path / "runs" / run.run_id(variant, "formal")
    write_json(formal / "state.json", {"status": "FAILED", "target_truth_read": False})
    score = tmp_path / "runs" / run.run_id(variant, "score")
    runtime = tmp_path / "runtime.json"
    write_json(runtime, {
        "variant": variant, "phase": "score", "run_id": score.name,
        "run_root": str(score), "project": str(tmp_path), "code_commit": "commit",
        "gpus": {"lora": 3, "wisig": 5},
    })

    def unexpected_score(*args, **kwargs):
        pytest.fail("Scorer launched for an unfrozen prediction matrix")

    monkeypatch.setattr(run.score_dispatch.subprocess, "run", unexpected_score)
    with pytest.raises(RuntimeError, match="truth stays closed"):
        run.dispatch(runtime)
    assert json.loads((score / "state.json").read_text(encoding="utf-8"))["status"] == "FAILED"


def test_one_failed_source_row_does_not_cancel_the_frozen_row(tmp_path, monkeypatch):
    variant = "feedback"
    train = tmp_path / "runs" / run.run_id(variant, "train")
    formal = tmp_path / "runs" / run.run_id(variant, "formal")
    train.parent.mkdir()
    launches = []
    monkeypatch.setattr(run.time, "sleep", lambda _: None)
    monkeypatch.setattr(run, "eligible_gpus", lambda: {3, 5})

    def start(folder, runtime, dataset, gpu):
        launches.append((folder, dataset))
        if folder == train and dataset == "lora":
            write_json(folder / dataset / "fit.json", {"status": "SOURCE_FROZEN"})
        failed = folder == train and dataset == "wisig"
        return SimpleNamespace(pid=gpu, poll=lambda: int(failed))

    monkeypatch.setattr(run, "start_worker", start)
    settings = {"variant": variant, "project": str(tmp_path), "gpus": {"lora": 3, "wisig": 5}}
    with pytest.raises(RuntimeError, match="train rows failed"):
        run.dispatch_workers(None, {**settings, "phase": "train", "run_root": str(train)})
    with pytest.raises(RuntimeError, match="formal rows failed"):
        run.dispatch_workers(None, {**settings, "phase": "formal", "run_root": str(formal)})

    assert (formal, "lora") in launches
    assert (formal, "wisig") not in launches
