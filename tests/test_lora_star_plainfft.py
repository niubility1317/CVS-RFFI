"""The plain Fourier baseline keeps the original STAR B source training recipe."""
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import native_iq_models, native_iq_train
from experiments.pamf_lora_main import star_b_iq8192_plainfft as plain
from experiments.star_pamf_practical.schedule import StratifiedCycleSampler


def test_iq_and_ordinary_complex_fft_have_no_padding_or_chirp_transform():
    x = torch.randn(3, 2, 8192)
    z = plain.encode(x)
    assert z.shape == (3, 2, 16384)
    torch.testing.assert_close(z[:, :, :8192], x, rtol=0, atol=0)
    expected = np.fft.fft(x[:, 0].numpy() + 1j * x[:, 1].numpy(), norm="ortho")
    np.testing.assert_allclose(z[:, 0, 8192:] + 1j * z[:, 1, 8192:], expected, atol=2e-6)
    with pytest.raises(ValueError):
        plain.encode(x[..., :-1])


def test_original_sampling_and_training_recipe_and_source_boundary():
    star, runner = plain.star, plain.runner
    runtime = {k: k for k in ("run_id", "run_root", "code_commit", "source_root", "satellite_root",
                              "u_satellite_root", "ibrff_model_root", "sdg_model_root", "target_root")}
    with ExitStack() as stack:
        for mod, names in [(runner, ("RUN", "METHOD", "job_config", "smoke")),
                           (native_iq_models, ("build", "input_for")),
                           (native_iq_train, ("iq_tensor",)),
                           (native_iq_train.common, ("_star_sampler",)),
                           (star, ("RECIPE", "encode_iq", "encode_view", "objective"))]:
            for name in names:
                stack.enter_context(patch.object(mod, name, getattr(mod, name)))
        plain.configure()
        cfg = runner.job_config(runtime, "train")
        pred = runner.job_config(runtime, "predict")
        assert runner.RUN == plain.RUN and star.encode_iq is plain.encode
        assert "target_root" not in cfg and pred["target_root"] == runtime["target_root"]
        for job in (cfg, pred):
            assert job["input_samples"] == 8192 and job["star_encoding_samples"] == 16384
            assert not job["star_paired_labeled"] and job["star_feature_pool_bins"] is None
        assert star.RECIPE.lr_model == .001 and star.RECIPE.pseudo_threshold == .95
        assert star.RECIPE.epochs == 200 and star.RECIPE.frozen_teacher_epoch == 80
        y = np.tile(np.repeat(np.arange(10), 56), 5)
        rx = np.repeat(np.arange(5), 560)
        sampler = native_iq_train.common._star_sampler(y, rx, 92001)
        assert isinstance(sampler, StratifiedCycleSampler)
        sampler.set_epoch(1)
        np.testing.assert_array_equal(np.sort(list(sampler)), np.arange(len(y)))
