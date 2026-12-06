"""Confidence thresholds and per-method recipes for LoRa PL0.95."""
from contextlib import ExitStack
from dataclasses import replace
from unittest import mock

import torch

from experiments.pamf_lora_main import cis_comparison_train as common
from experiments.pamf_lora_main import native_iq_drift_raw as drift
from experiments.pamf_lora_main import native_iq_models as models
from experiments.pamf_lora_main import native_iq_sdg_b32 as star_runner
from experiments.pamf_lora_main import native_iq_train as train
from experiments.pamf_lora_main import native_iq_full8192_drift_pl095 as d095
from experiments.pamf_lora_main import native_iq_full8192_star_b_pl095 as s095
from experiments.pamf_lora_main import ra_author_pl as author
from experiments.pamf_lora_main import ra_author_w24sat as sat
from experiments.pamf_lora_main import ra_author_w24sat_pl095 as a095
from experiments.star_pamf_practical import training as star


def test_author_confidence_threshold_excludes_low_confidence():
    prob = torch.tensor([.94, .96])
    logits = torch.stack((prob.log(), (1-prob).log()), dim=1)
    student = torch.zeros_like(logits, requires_grad=True)
    loss, accepted = author.pseudo_label_loss(logits, student, .95)
    assert accepted == 1
    loss.backward()
    assert student.grad[0].abs().sum() == 0
    assert student.grad[1].abs().sum() > 0


def test_star_uses_point95_on_both_confidences():
    probabilities = torch.tensor([.96, .96, .94])
    clean = torch.stack((probabilities.log(), (1-probabilities).log()),dim=1).requires_grad_()
    teacher = torch.tensor([[.96,.04],[.94,.06],[.96,.04]])
    cfg = replace(star.RECIPE,pseudo_threshold=.95)
    loss, accepted = star.pseudo_loss(clean, clean, teacher, cfg)
    assert int(accepted) == 1
    loss.backward()
    assert clean.grad[0].abs().sum() > 0
    assert clean.grad[1:].abs().sum() == 0


def test_drift_recipe_retains_selected_weights_and_changes_threshold():
    fields = ('run_id','run_root','code_commit','source_root','satellite_root','u_satellite_root','ibrff_model_root','sdg_model_root','target_root')
    runtime = {x:x for x in fields}
    with ExitStack() as stack:
        for obj,name in ((drift,'RUN'),(drift,'METHOD'),(drift,'BUDGET'),(drift,'job_config'),(drift,'SEPARATION_WEIGHT'),(drift,'PL_WEIGHT'),(drift,'RX_CE_WEIGHT'),(train,'THRESHOLD'),(train,'iq_tensor'),(models,'build'),(models,'input_for'),(star,'encode_iq'),(star,'encode_view')):
            stack.enter_context(mock.patch.object(obj,name,getattr(obj,name)))
        d095.configure()
        config=drift.job_config(runtime,'train')
        assert drift.RUN == d095.RUN and drift.BUDGET == (200,32,.0001,1)
        assert train.THRESHOLD == .95 and config['requested_pl_threshold'] == .95
        assert config['drift_pl_weight'] == .25 and config['drift_rx_ce_weight'] == .5
        assert config['drift_lambda_mse'] == .0002 and config['input_samples'] == 8192
        assert 'target_root' not in config


def test_star_recipe_keeps_core_and_changes_threshold():
    fields = ('run_id','run_root','code_commit','source_root','satellite_root','u_satellite_root','ibrff_model_root','sdg_model_root','target_root')
    runtime = {x:x for x in fields}
    with ExitStack() as stack:
        for obj,name in ((star_runner,'RUN'),(star_runner,'METHOD'),(star_runner,'job_config'),(star_runner,'smoke'),(star,'RECIPE'),(train,'iq_tensor'),(models,'build'),(models,'input_for'),(star,'encode_iq'),(star,'encode_view')):
            stack.enter_context(mock.patch.object(obj,name,getattr(obj,name)))
        s095.configure()
        config=star_runner.job_config(runtime,'train')
        assert star_runner.RUN == s095.RUN and star.RECIPE.pseudo_threshold == .95
        assert star.RECIPE.frozen_teacher_epoch == 40 and star.RECIPE.labeled_ce_ramp_end == 55
        assert star.RECIPE.pseudo_weight == 9 and config['input_samples'] == 8192
        assert config['star_pseudo_threshold'] == .95 and 'target_root' not in config


def test_author_recipe_is_single_seed_and_threshold095():
    with ExitStack() as stack:
        for obj,name in ((sat,'RUN'),(sat,'PL_THRESHOLD'),(sat,'build_cache'),(sat,'smoke'),(author,'next_seeds'),(author,'RUN'),(author,'PL_THRESHOLD'),(author,'VARIANTS')):
            stack.enter_context(mock.patch.object(obj,name,getattr(obj,name)))
        a095.configure()
        assert sat.RUN == author.RUN == a095.RUN
        assert sat.PL_THRESHOLD == author.PL_THRESHOLD == .95
        assert author.next_seeds(.99) == () and author.VARIANTS == ('pl',)
        assert sat.build_cache is a095.reuse_source_cache and sat.smoke is a095.smoke_reused
