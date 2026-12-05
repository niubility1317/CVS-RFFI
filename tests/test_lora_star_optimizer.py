"""STAR B optimizer-only tuning keeps the recipe and data boundary intact."""
from unittest import mock

import torch

from experiments.pamf_lora_main import native_iq_star_adamwd as candidate
from experiments.pamf_lora_main import native_iq_train as train
from experiments.star_pamf_practical import training as star


def test_star_weight_decay_changes_only_model_optimizer():
    model, domain = torch.nn.Linear(4, 3), torch.nn.Linear(3, 2)
    base, base_domain = train._star_optimizers(model, domain, star.RECIPE, {})
    tuned, tuned_domain = train._star_optimizers(model, domain, star.RECIPE,
                                                  {"star_model_weight_decay": 1e-4})
    assert base.defaults["weight_decay"] == 0.
    assert base_domain.defaults["weight_decay"] == 0.
    assert tuned.defaults["weight_decay"] == 1e-4
    assert tuned_domain.defaults["weight_decay"] == 0.
    assert tuned.defaults["lr"] == star.RECIPE.lr_model
    assert tuned_domain.defaults["lr"] == star.RECIPE.lr_domain


def test_star_candidate_retains_b_recipe_and_source_only_training_config():
    keys = ("run_id", "run_root", "code_commit", "source_root", "satellite_root",
            "u_satellite_root", "ibrff_model_root", "sdg_model_root", "target_root")
    runtime = {k: k for k in keys}
    original = star.RECIPE
    with mock.patch.object(star, "RECIPE", original), mock.patch.object(candidate.runner, "RUN"), \
         mock.patch.object(candidate.runner, "METHOD"), mock.patch.object(candidate.runner, "job_config"), \
         mock.patch.object(candidate.runner, "smoke"):
        candidate.configure()
        config = candidate.job_config(runtime, "train")
        assert candidate.runner.RUN == candidate.RUN
        assert candidate.runner.METHOD == "star_b"
        assert config["star_model_weight_decay"] == 1e-4
        assert "target_root" not in config
        assert star.RECIPE.frozen_teacher_epoch == 40
        assert star.RECIPE.labeled_ce_ramp_end == 55
        assert star.RECIPE.pseudo_threshold == original.pseudo_threshold
        assert star.RECIPE.pseudo_weight == original.pseudo_weight
        assert star.RECIPE.pseudo_sg_weight == original.pseudo_sg_weight
        assert star.RECIPE.average_from == original.average_from
        assert star.RECIPE.average_decay == original.average_decay
