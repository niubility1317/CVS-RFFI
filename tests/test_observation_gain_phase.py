import math
import json
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np
import pytest

from experiments.pamf_lora_main.observation_gain_train import (
    phase_cycles_from_rotation,
    source_phase_cycles,
    objective,
    restoration_target,
    simulate_packet,
)
from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import CONTEXT_RUN, COORDINATE_RUN, FIR_RUN, TIMING_RUN, CONTINUOUS_RUN, SPECTRAL_RUN, FRAME_RUN, CLEAN_FRAME_RUN, NOISE_CONTEXT_RUN, RELATIVE_NOISE_RUN, REPEAT_DIRECTION_RUN, SPECTRAL_REPEAT_RUN, GLOBAL_PHASE_RUN, PHASE_SUPERVISION_RUN, STFT_DIRECTION_RUN, ACTION_FIDELITY_RUN, LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN, TRIALS, child, expanded_selection, recipe_for, shared
from experiments.pamf_lora_main.shared_iq_restorer import ContinuousPacketTiming, SpectralPacketTiming, delay_wave


@pytest.mark.parametrize("run", [LARGE_SOURCE_RUN, LARGE_SCHEDULE_RUN])
def test_expanded_source_lora_worker_enforces_pool_memory_before_launch(tmp_path, run):
    runtime = tmp_path / "runtime.json"
    runtime.write_text(json.dumps({"run_id": run}))
    with patch.object(shared, "free_memory", return_value={6: 8191}):
        with pytest.raises(RuntimeError, match="8192 MiB"):
            child(tmp_path, runtime, "train", "lora", "pool_base", 6)
    assert not (tmp_path / "lora" / "pool_base" / "train.log").exists()


def test_expanded_schedule_changes_only_update_budget():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    first, second = (recipe_for(recipe, trial) for trial in TRIALS[LARGE_SCHEDULE_RUN].values())
    assert first["model"] == second["model"] and first["loss"] == second["loss"]
    assert first["optimizer"]["steps"] == 1280 and second["optimizer"]["steps"] == 2560
    assert first["optimizer"]["effective_batch"] == second["optimizer"]["effective_batch"] == 20


def test_expanded_source_selection_is_receiver_balanced_and_excludes_holdout():
    ids = np.arange(5 * 2600)
    receivers = np.repeat(np.arange(5), 2600)
    held = np.concatenate([ids[receivers == receiver][:12] for receiver in range(5)])
    selected, rx, scenes, causal = expanded_selection(ids, receivers, held, 123)
    assert len(selected) == len(np.unique(selected)) == 12800
    assert np.intersect1d(selected, held).size == 0
    assert np.array_equal(receivers[selected], rx)
    assert np.array_equal(np.unique(rx, return_counts=True)[1], np.full(5, 2560))
    assert len(scenes) == len(causal) == len(selected)
    np.testing.assert_array_equal(selected, expanded_selection(ids, receivers, held, 123)[0])
    with pytest.raises(ValueError):
        expanded_selection(ids, receivers, np.array([-1]), 123)
    with pytest.raises(ValueError):
        expanded_selection(ids[:1000], receivers[:1000], np.array([], dtype=int), 123)


def test_action_fidelity_variants_change_only_source_action_loss_weight():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    first, second = (recipe_for(recipe, trial) for trial in TRIALS[ACTION_FIDELITY_RUN].values())
    model = ObservationGainRestorer(first["model"])
    clean = torch.randn(1, 256, dtype=torch.complex64)
    noise = .1 * torch.randn(1, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=clean * 1j,
                 observed=clean[:, None] + noise, noise=noise, causal=torch.zeros(1, dtype=torch.bool))
    low, costs = objective(model, batch, first["loss"])
    high, _ = objective(model, batch, second["loss"])
    torch.testing.assert_close(high - low, (3. - .9) * costs["action_fidelity"], atol=1e-5, rtol=1e-5)


def test_local_spectral_direction_affects_noise_at_both_native_lengths():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    for trial in TRIALS[STFT_DIRECTION_RUN].values():
        model = ObservationGainRestorer(recipe_for(recipe, trial)["model"])
        with torch.no_grad():
            model.stage.spectral_direction.net[-1].bias[2] = .4
        for length in (256, 8192):
            residual = torch.randn(1, length, dtype=torch.complex64)
            zero = torch.zeros_like(residual)
            features = model.stage.features(zero, zero, residual, zero)
            direction, estimate = model.stage.noise(features, zero, residual, "learned", zero)
            assert direction.shape == estimate.shape == residual.shape
            assert torch.isfinite(estimate).all() and direction.abs().mean() > 0


def test_global_phase_supervision_points_toward_source_gauge():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    cfg = recipe_for(recipe, TRIALS[PHASE_SUPERVISION_RUN]["phase05"])
    model = ObservationGainRestorer(cfg["model"])
    clean = torch.randn(2, 256, dtype=torch.complex64)
    noise = .1 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean * 1j, signal=clean * 1j,
                 observed=clean[:, None] + noise, noise=noise, causal=torch.zeros(2, dtype=torch.bool))
    _, costs = objective(model, batch, cfg["loss"])
    torch.testing.assert_close(costs["global_phase_supervision"], torch.tensor(1.), atol=1e-6, rtol=0)
    costs["global_phase_supervision"].backward()
    assert model.phase[-1].bias.grad[2] < 0


def test_global_phase_action_represents_constant_rotation_at_both_lengths():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    model = ObservationGainRestorer(recipe_for(recipe, TRIALS[GLOBAL_PHASE_RUN]["global_raw"])["model"])
    with torch.no_grad():
        model.phase[-1].bias[2] = torch.atanh(torch.tensor(.5))
    for length in (256, 8192):
        value = torch.randn(1, length, dtype=torch.complex64)
        rotation = model.receive_action(value, value, None, torch.zeros_like(value)).channel.rotation
        torch.testing.assert_close(rotation, torch.full_like(rotation, 1j), atol=2e-6, rtol=2e-6)


def test_spectral_repeat_real_gain_reaches_observation_noise_estimate():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    for trial in TRIALS[SPECTRAL_REPEAT_RUN].values():
        model = ObservationGainRestorer(recipe_for(recipe, trial)["model"])
        with torch.no_grad():
            model.stage.spectral_repeat[-1].bias.fill_(.5)
        for length in (256, 8192):
            repeat = torch.randn(1, length, dtype=torch.complex64)
            zero = torch.zeros_like(repeat)
            features = model.stage.features(zero, zero, zero, repeat)
            _, estimate = model.stage.noise(features, zero, zero, "learned", repeat)
            expected = -trial["repeat_spectral_limit"] * torch.tanh(torch.tensor(.5)) * torch.tanh(torch.tensor(.55)) * repeat
            torch.testing.assert_close(estimate, expected, atol=2e-6, rtol=2e-5)


def test_repeat_direction_uses_bounded_real_coefficient_in_same_stage():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    for trial in TRIALS[REPEAT_DIRECTION_RUN].values():
        cfg = recipe_for(recipe, trial)
        model = ObservationGainRestorer(cfg["model"])
        with torch.no_grad():
            model.stage.repeat_gate.bias.fill_(.5)
        for length in (256, 8192):
            repeat = torch.randn(1, length, dtype=torch.complex64)
            zero = torch.zeros_like(repeat)
            features = model.stage.features(zero, zero, zero, repeat)
            direction, estimate = model.stage.noise(features, zero, zero, "learned", repeat)
            torch.testing.assert_close(direction, -trial["repeat_direction_limit"] * torch.tanh(torch.tensor(.5)) * repeat)
            assert torch.isfinite(estimate).all()


def test_noise_context_uses_same_parameter_count_and_native_lengths():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    models = [ObservationGainRestorer(recipe_for(recipe, trial)["model"]) for trial in TRIALS[NOISE_CONTEXT_RUN].values()]
    assert [model.stage.encoder[4].dilation for model in models] == [(32,), (64,)]
    assert len({sum(p.numel() for p in model.parameters()) for model in models}) == 1
    for model in models:
        for length in (256, 8192):
            value = torch.randn(1, length, dtype=torch.complex64)
            assert model(value).shape == value.shape


def test_relative_noise_penalty_treats_packet_noise_scales_equally():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    cfg = recipe_for(recipe, TRIALS[RELATIVE_NOISE_RUN]["rel100"])
    model = ObservationGainRestorer(cfg["model"])
    clean = torch.randn(2, 256, dtype=torch.complex64)
    noise = torch.ones(2, 2, 256, dtype=torch.complex64) * torch.tensor([.01, .3])[:, None, None]
    batch = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise,
                 noise=noise, causal=torch.zeros(2, dtype=torch.bool))
    total, costs = objective(model, batch, cfg["loss"])
    torch.testing.assert_close(costs["noise_relative"], torch.tensor(1.))
    total.backward()
    assert torch.isfinite(total)


def test_source_phase_matches_model_coordinate_on_native_lengths():
    torch.manual_seed(7)
    for length in (256, 8192):
        time = torch.arange(length, dtype=torch.float32)
        reference = torch.complex(torch.randn(2, length), torch.randn(2, length))
        rotation = torch.polar(torch.ones(length), 2 * math.pi * 3.25 * time / length)
        signal = reference * rotation
        signal[1] = delay_wave(signal[1], 24)
        causal = torch.tensor([False, True])
        target = source_phase_cycles(reference, signal, causal, 8.)
        torch.testing.assert_close(target, torch.tensor([3.25, 3.25]))
        slope = torch.tensor(3.25, requires_grad=True)
        position = torch.linspace(-1., 1., length)
        angle = 2 * math.pi * slope * time / length + 1.57 * position.square()
        model_rotation = torch.polar(torch.ones_like(angle), angle)[None, :]
        inferred = phase_cycles_from_rotation(model_rotation)
        torch.testing.assert_close(inferred, slope[None], atol=2e-5, rtol=2e-5)
        inferred.sum().backward()
        torch.testing.assert_close(slope.grad, torch.tensor(1.), atol=2e-5, rtol=2e-5)


def test_shared_long_context_accepts_both_native_lengths():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    for trial in TRIALS[CONTEXT_RUN].values():
        cfg = recipe_for(recipe, trial)
        model = ObservationGainRestorer(cfg["model"])
        for length in (256, 8192):
            value = torch.randn(2, length, dtype=torch.complex64)
            rotation = model.receive_action(value, value, None, value * 0).channel.rotation
            assert rotation.shape == value.shape
            assert torch.isfinite(rotation).all()
            assert model.phase[0].in_features == 14


def test_raw_coordinate_trains_action_against_same_packet_clean():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    cfg = recipe_for(recipe, TRIALS[COORDINATE_RUN]["rawshort"])
    model = ObservationGainRestorer(cfg["model"])
    clean = torch.randn(2, 256, dtype=torch.complex64)
    noise = torch.randn(2, 2, 256, dtype=torch.complex64) * .1
    batch = {"clean": clean, "reference": clean * 1j, "signal": clean,
             "observed": clean[:, None] + noise, "noise": noise, "causal": torch.zeros(2, dtype=torch.bool)}
    original = model._restore
    with patch.object(model, "_restore", wraps=original) as restore:
        loss, _ = objective(model, batch, cfg["loss"])
    torch.testing.assert_close(restore.call_args_list[0].kwargs["reference"], clean.repeat_interleave(2, 0))
    assert torch.isfinite(loss)


def test_fir_range_changes_only_the_bounded_tap_deviation():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    models = [ObservationGainRestorer(recipe_for(recipe, trial)["model"]) for trial in TRIALS[FIR_RUN].values()]
    models[1].load_state_dict(models[0].state_dict())
    with torch.no_grad():
        for model in models:
            model.fir.net[-1].bias.fill_(.4)
    value = torch.randn(2, 256, dtype=torch.complex64)
    impulses = [torch.fft.ifft(model.fir(value, value).response) for model in models]
    identity = torch.zeros_like(impulses[0]); identity[:, 0] = 1
    torch.testing.assert_close(impulses[1] - identity, 2 * (impulses[0] - identity), atol=2e-6, rtol=2e-6)


def test_timing_weight_only_increases_causal_observation_loss():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    baseline = recipe_for(recipe, TRIALS[FIR_RUN]["fir36"])
    balanced = recipe_for(recipe, TRIALS[TIMING_RUN]["timing3"])
    model = ObservationGainRestorer(baseline["model"])
    clean = torch.randn(2, 256, dtype=torch.complex64)
    noise = torch.randn(2, 2, 256, dtype=torch.complex64) * .1
    batch = {"clean": clean, "reference": clean, "signal": clean,
             "observed": clean[:, None] + noise, "noise": noise, "causal": torch.tensor([False, True])}
    _, old_cost = objective(model, batch, baseline["loss"])
    _, new_cost = objective(model, batch, balanced["loss"])
    logits = model._restore(batch["observed"].flatten(0, 1), reference=clean.repeat_interleave(2, 0)).timing_logit[:, 0]
    labels = batch["causal"].repeat_interleave(2)
    per_example = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
    expected = (2 * per_example * labels).mean()
    torch.testing.assert_close(new_cost["timing"] - old_cost["timing"], expected)


def test_zero_context_retains_same_source_packet_and_noise_pair():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    rng = np.random.default_rng(7)
    for length, sample_hz, carrier_hz in ((256, 25e6, 2462e6), (8192, 1e6, 915e6)):
        raw = (rng.normal(size=length) + 1j * rng.normal(size=length)).astype(np.complex64)
        args = (raw, 11, "source-rx", "practical_low_urban", True, sample_hz, carrier_hz, recipe["sampling"])
        reflected = simulate_packet(*args)
        zero = simulate_packet(*args, zero_context=True)
        np.testing.assert_array_equal(reflected[0], zero[0])
        np.testing.assert_allclose(zero[2], zero[3][None, :] + zero[4], rtol=1e-6, atol=1e-6)
        assert np.linalg.norm(reflected[2] - zero[2]) > 0


def test_continuous_timing_has_correct_endpoints_adjoint_and_gradient():
    for length in (256, 8192):
        x = torch.randn(2, length, dtype=torch.complex64)
        y = torch.randn(2, length, dtype=torch.complex64)
        for fraction in (0., 1.):
            timing = ContinuousPacketTiming(torch.zeros(2, 1), torch.full((2, 1), fraction), 24)
            expected = x if fraction == 0. else delay_wave(x, 24)
            torch.testing.assert_close(timing.apply(x), expected)
        gate = torch.tensor([[.31], [.64]], requires_grad=True)
        timing = ContinuousPacketTiming(torch.zeros(2, 1), gate, 24)
        left = (timing.apply(x).conj() * y).sum().real
        right = (x.conj() * timing.adjoint(y)).sum().real
        torch.testing.assert_close(left, right, atol=2e-4, rtol=2e-5)
        left.backward()
        assert torch.isfinite(gate.grad).all() and bool((gate.grad.abs() > 0).all())


def test_fresh_continuous_restorer_starts_near_identity():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    torch.manual_seed(9)
    model = ObservationGainRestorer(recipe_for(recipe, TRIALS[CONTINUOUS_RUN]["soft1"])["model"])
    with torch.no_grad():
        for length in (256, 8192):
            x = torch.randn(2, length, dtype=torch.complex64)
            restored = model(x)
            relative_edit = ((restored - x).abs().square().mean(-1) / x.abs().square().mean(-1)).sqrt()
            assert bool((relative_edit < .03).all())


def test_spectral_timing_adjoint_endpoints_and_phase_only_transform():
    for length in (256, 8192):
        x = torch.randn(2, length, dtype=torch.complex64)
        y = torch.randn(2, length, dtype=torch.complex64)
        for fraction in (0., 1.):
            timing = SpectralPacketTiming(torch.zeros(2, 1), torch.full((2, 1), fraction), 24)
            expected = x if fraction == 0. else delay_wave(x, 24)
            torch.testing.assert_close(timing.apply(x), expected, atol=1e-5, rtol=1e-5)
        gate = torch.tensor([[.31], [.64]], requires_grad=True)
        timing = SpectralPacketTiming(torch.zeros(2, 1), gate, 24)
        left = (timing.apply(x).conj() * y).sum()
        right = (x.conj() * timing.adjoint(y)).sum()
        torch.testing.assert_close(left, right, atol=2e-4, rtol=2e-5)
        extended = x[..., timing.indices(length, x.device)]
        torch.testing.assert_close(timing.transform(extended, -1.).abs().square().sum(-1),
                                   extended.abs().square().sum(-1), atol=2e-3, rtol=2e-5)
        left.real.backward()
        assert torch.isfinite(gate.grad).all() and bool((gate.grad.abs() > 0).all())


def test_output_frame_uses_the_same_timing_and_known_source_target():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    parent = ObservationGainRestorer(recipe_for(recipe, TRIALS[SPECTRAL_RUN]["spec1"])["model"])
    framed = ObservationGainRestorer(recipe_for(recipe, TRIALS[FRAME_RUN]["frame4"])["model"])
    framed.load_state_dict(parent.state_dict())
    with torch.no_grad():
        for length in (256, 8192):
            x = torch.randn(2, length, dtype=torch.complex64)
            scale = x.abs().square().mean(-1, keepdim=True).sqrt()
            timing = parent.timing(x / scale)
            torch.testing.assert_close(framed(x), timing.apply(parent(x)), atol=2e-5, rtol=2e-5)
            causal = torch.tensor([False, True])
            target = restoration_target(x, causal, True)
            torch.testing.assert_close(target[0], x[0])
            torch.testing.assert_close(target[1], delay_wave(x[1], 24))


def test_stronger_clean_variants_change_only_identity_weight():
    recipe = json.loads((Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text())
    parent = recipe_for(recipe, TRIALS[FRAME_RUN]["frame16"])
    for trial in TRIALS[CLEAN_FRAME_RUN].values():
        candidate = recipe_for(recipe, trial)
        assert candidate["model"] == parent["model"]
        assert candidate["optimizer"] == parent["optimizer"]
        assert {k: v for k, v in candidate["loss"].items() if k != "clean_identity"} == {
            k: v for k, v in parent["loss"].items() if k != "clean_identity"
        }
        assert candidate["loss"]["clean_identity"] in (64., 256.)
