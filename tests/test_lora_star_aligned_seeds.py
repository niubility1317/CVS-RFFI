import json
import numpy as np
import pytest
import torch
from pathlib import Path
from experiments.pamf_lora_main import star_b_iq8192_aligned_seeds as extension
from experiments.pamf_lora_main import star_b_iq8192_e200_report as report
from experiments.pamf_lora_main import native_iq_train as train


@pytest.mark.parametrize("seed", [2026092701, 2026092703])
def test_aligned_seed_and_isolation(seed, monkeypatch):
    compact = extension.compact
    runner, star, warm = compact.runner, compact.star, extension.warm
    for obj, names in [(runner, ("SEED", "RUN", "METHOD", "job_config", "smoke")),
                       (warm, ("SEED",)), (warm.original, ("SEED",)),
                       (train.common, ("_star_sampler",)), (train, ("iq_tensor",)),
                       (train.models, ("build", "input_for")),
                       (star, ("RECIPE", "encode_iq", "encode_view", "objective"))]:
        for name in names:
            monkeypatch.setattr(obj, name, getattr(obj, name))
    rid = report.ROWS[f"aligned-s{seed % 100:02d}-fast"][0]
    extension.configure(rid)
    rt = {k: k for k in ("run_root", "code_commit", "source_root", "satellite_root",
                          "u_satellite_root", "ibrff_model_root", "sdg_model_root", "target_root")}
    rt["run_id"] = rid
    assert runner.SEED == seed and runner.RUN == rid
    for kind in ("smoke", "train", "predict"):
        job = runner.job_config(rt, kind)
        assert job["seed"] == seed and ("target_root" in job) == (kind == "predict")
        assert job["star_iq_mode"] == "phase_aligned" and job["star_encoding_samples"] == 9216
    assert train.common._star_sampler is compact.PairedSampler
    assert (star.RECIPE.epochs, star.RECIPE.lr_model, star.RECIPE.pseudo_threshold) == (200, .0005, .95)
    with pytest.raises(ValueError, match="independently"):
        report.check_results(dict(status="SOURCE_FROZEN", seed=seed, epoch=200),
                             dict(status="SCORED_COMPLETE", run_id=rid, seed=2026092702,
                                  truth_last=True, n=30000), [], rid)


def test_mask_counter_keeps_same_draws():
    a, b = np.random.default_rng(24), np.random.default_rng(24)
    for n in (16, 32):
        clean = torch.zeros(n, 2, 8)
        view, count = train._star_view(clean, clean + 1, .63, a)
        mask = torch.tensor((b.random(n) < .63).tolist())
        assert torch.equal(view[:, 0, 0].bool(), mask) and count == int(mask.sum())


def test_historical_aligned_anchor():
    cfg = json.loads((Path(__file__).parents[1] / "configs/star_b_lora_aligned_e200_20261213.json").read_text())
    assert cfg["run_id"] == extension.compact.ALIGNED
    assert cfg["reference_run"]["metrics"]["target_clean_correct"] == 26508
    from statistics import mean, stdev
    rows = cfg["per_seed"]
    assert [row["seed"] for row in rows] == cfg["model_seeds"] == [2026092701, 2026092702, 2026092703]
    scores = [row["target_clean_correct"] / 30000 for row in rows]
    assert cfg["metrics"]["target_clean_accuracy"] == pytest.approx(mean(scores))
    assert cfg["metrics"]["target_clean_accuracy_sample_sd"] == pytest.approx(stdev(scores))
    assert set(cfg["validation_run_ids"]) == {cfg["run_id"], *extension.SEEDS}


def test_official_fresh50_and_archived_filter():
    from experiments.pamf_lora_main.star_sg100 import RUNS
    root = Path(__file__).parents[1]
    registry = json.loads((root / "configs/lora_comparison_methods_current.json").read_text())
    cfg = json.loads((root / registry["versions"]["STAR B"]).read_text())
    old = json.loads((root / cfg["previous_config"]).read_text())
    assert RUNS[old["run_id"]] == old["variant"] == "filter"
    assert old["superseded_by"] == cfg["run_id"]
    assert RUNS[cfg["run_id"]] == cfg["variant"] == "fresh50"
    assert cfg["training"]["star_fresh_probability"] == .5
    assert cfg["model_seeds"] == registry["model_seeds_by_method"]["STAR B"] == [2026092702]
    assert cfg["training"]["epochs"] == cfg["checkpoint"]["epoch"] == 100
    assert cfg["input"]["clean_time_taper_bins"] is None
    assert cfg["input"]["star_sg_taper_bins"] == [80, 96]
    metrics = cfg["metrics"]
    assert metrics["seed_count"] == len(cfg["per_seed"]) == 1
    assert metrics["target_clean_accuracy"] == pytest.approx(27268 / 30000)
    scenes = [v for k, v in metrics["views"].items() if k != "clean"]
    assert len(scenes) == 6
    assert metrics["target_six_accuracy"] == pytest.approx(sum(v["correct"] for v in scenes) / 180000)
