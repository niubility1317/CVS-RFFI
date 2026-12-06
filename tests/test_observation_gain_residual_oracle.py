from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import observation_gain_residual_oracle as probe
from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from test_observation_gain_residual_supervision import RECIPE


@pytest.mark.parametrize("length", (256, 8192))
def test_real_projection_obeys_sign_and_bound_at_native_lengths(length):
    torch.manual_seed(61)
    residual = torch.randn(4, length, dtype=torch.complex64)
    residual[-1].zero_()
    multiplier = torch.tensor([.21, -.9, 1j, 1.], dtype=torch.complex64)
    target = multiplier[:, None] * residual
    target[-1].fill_(.5 + .5j)
    correction = probe.real_residual_projection(residual, target, torch.hann_window(128))
    expected = torch.tensor([.21, -.35, 0., 0.])[:, None] * residual
    torch.testing.assert_close(correction, expected)


class ScaledReceiveAction:
    channel = SimpleNamespace(rotation=None)

    def apply(self, wave):
        return (.9 + .2j) * wave

    def adjoint(self, wave):
        return (.9 - .2j) * wave


def test_diagnostic_keeps_matching_doses_and_restores_the_frozen_solver():
    torch.manual_seed(627)
    cfg = probe.protocol.recipe_for(RECIPE, probe.protocol.TRIALS[probe.PARENT][probe.ARM])
    model = ObservationGainRestorer(cfg["model"])
    oracle = ScaledReceiveAction()
    signal = oracle.apply(torch.randn(2, 256, dtype=torch.complex64))
    raw = signal + .25 * torch.randn_like(signal)
    with torch.no_grad():
        model.phase[-1].bias[0] = .1
        model.stage.innovation_gain.net[-1].bias.fill_(-.8)
        original = model(raw)
        readouts, metrics = probe.solver_readouts(model, raw, signal, oracle)
        assert len(readouts) == len(probe.MODES)
        assert all(wave.shape == raw.shape and wave.isfinite().all() for wave in readouts)
        torch.testing.assert_close(readouts[1], original, atol=0, rtol=0)
        torch.testing.assert_close(model(raw), original, atol=0, rtol=0)
        torch.testing.assert_close(readouts[probe.MODES.index("exact_noise")],
                                   model._restore(raw, known_noise=raw - signal).restored)
        assert not torch.allclose(readouts[probe.MODES.index("exact_noise")],
                                  readouts[probe.MODES.index("exact_action_noise")])
        for stage in (1, 2):
            learned = metrics[f"learned_stage{stage}_gain_ratio"]
            attained = metrics[f"oracle_real_capped_stage{stage}_gain_ratio"]
            assert all(a <= b + 1e-6 for a, b in zip(attained, learned, strict=True))
            assert all(metrics[f"exact_direction_equal_stage{stage}_dose_match"])


def test_factorial_changes_action_upstream_and_preserves_native_solver():
    torch.manual_seed(1294)
    plan = probe.diagnostic(probe.FACTORIAL_RUN)
    cfg = probe.protocol.recipe_for(RECIPE, probe.protocol.TRIALS[plan.parent][plan.arm])
    model = ObservationGainRestorer(cfg["model"])
    oracle = ScaledReceiveAction()
    signal = oracle.apply(torch.randn(2, 256, dtype=torch.complex64))
    raw = signal + .25 * torch.randn_like(signal)
    with torch.no_grad():
        model.stage.innovation_gain.net[-1].bias.fill_(-.3)
        original = model(raw)
        waves, metrics = probe.factorial_readouts(model, raw, signal, oracle)
        decided = dict(zip(plan.modes, waves, strict=True))
        torch.testing.assert_close(decided["learned"], original, atol=0, rtol=0)
        torch.testing.assert_close(decided["exact_noise"], model._restore(raw, known_noise=raw - signal).restored)
        torch.testing.assert_close(model(raw), original, atol=0, rtol=0)
        assert (model.config["solve_strength"], model.config["cg_steps"]) == (.7, 4)
        assert not torch.allclose(decided["exact_action_noise"], decided["exact_noise"])
        assert not torch.allclose(decided["exact_action"], decided["exact_action_noise"])
        assert min(metrics["exact_action_stage1_incoming_residual_change_ratio"]) > 1e-4
        assert max(metrics["exact_action_noise_stage1_remaining_noise_ratio"]) < 1e-5
        model.config["cg_steps"] = 2
        with pytest.raises(ValueError, match="0.7/CG4"):
            probe.factorial_readouts(model, raw, signal, oracle)


def test_factorial_interaction_handles_positive_negative_and_additive_cases():
    hits = {
        "learned": np.array([False, False, False, True]),
        "exact_noise": np.array([False, True, True, False]),
        "exact_action": np.array([False, True, False, False]),
        "exact_action_noise": np.array([True, True, True, True]),
    }
    np.testing.assert_array_equal(probe.factorial_interaction(hits), [1, -1, 0, 2])
    with pytest.raises(ValueError, match="registered"):
        probe.diagnostic("unknown")



def test_partial_direction_preserves_dose_and_handles_unavailable_directions():
    signal = torch.ones(3, 256, dtype=torch.complex64)
    h = signal * torch.tensor([[2.], [2.], [0.]])
    n = signal * torch.tensor([[4j], [0.], [3.]])
    same, joint = probe.partial_noise_edits(h, n)
    torch.testing.assert_close(probe.packet_norm(same), probe.packet_norm(h))
    torch.testing.assert_close(same[0], 2 * signal[0] * (.75 + .25j) / abs(.75 + .25j))
    torch.testing.assert_close(joint[0], 1.5 * same[0])
    torch.testing.assert_close(joint[1], h[1] * .5)
    torch.testing.assert_close(joint[2], h[2])


@torch.no_grad()
def test_total_axes_include_both_disturbance_heads_at_the_original_solve():
    torch.manual_seed(126)
    plan = probe.diagnostic(probe.TOTAL_AXES_RUN)
    cfg = probe.protocol.recipe_for(RECIPE, probe.protocol.TRIALS[plan.parent][plan.arm])
    model = ObservationGainRestorer(cfg["model"])
    model.stage.direction.bias.fill_(.15)
    model.stage.innovation_gain.net[-1].bias.fill_(-.4)
    raw = torch.randn(2, 256, dtype=torch.complex64)
    known = .25 * torch.randn_like(raw)
    waves, m = probe.total_axis_readouts(model, raw, raw - known, None)
    rows = dict(zip(plan.modes, waves, strict=True))
    torch.testing.assert_close(rows["learned"], model(raw), rtol=0, atol=0)
    torch.testing.assert_close(rows["exact_noise"], model._restore(raw, known_noise=known).restored)
    assert not torch.allclose(rows["partial_direction"], rows["partial_joint"])
    learned = model._restore(raw, capture=True)
    for j, stage in enumerate(learned.stages, 1):
        total = stage.noise + stage.innovation_edit
        expected = probe.packet_norm(total) / probe.packet_norm(raw)
        torch.testing.assert_close(torch.tensor(m[f"learned_stage{j}_rms_ratio"]), expected.flatten())
        torch.testing.assert_close(torch.tensor(m[f"exact_direction_stage{j}_rms_ratio"]), expected.flatten())
        torch.testing.assert_close(torch.tensor(m[f"partial_direction_stage{j}_rms_ratio"]), expected.flatten())
        torch.testing.assert_close(torch.tensor(m[f"exact_dose_stage{j}_rms_ratio"]),
                                   (probe.packet_norm(known) / probe.packet_norm(raw)).flatten())



def test_aligned_shape_preserves_prior_rms_and_phase_when_the_shapes_match():
    reference = torch.randn(3, 256, dtype=torch.complex64)
    scale = torch.polar(torch.tensor([.17, 3., 1.]), torch.tensor([.7, -.4, 1.4]))[:, None]
    prior = reference * scale
    torch.testing.assert_close(probe.align_shape(reference, prior), prior)
    torch.testing.assert_close(probe.align_shape(torch.zeros_like(reference), prior), torch.zeros_like(prior))


@torch.no_grad()
def test_delivered_axes_hold_stage_one_and_match_actual_waveform_doses():
    torch.manual_seed(131)
    plan = probe.diagnostic(probe.DELIVERED_AXIS_RUN)
    cfg = probe.protocol.recipe_for(RECIPE, probe.protocol.TRIALS[plan.parent][plan.arm])
    model = ObservationGainRestorer(cfg["model"])
    model.solve_relaxation_head.net[-1].bias.fill_(-1.)
    model.timing.net[-1].bias.fill_(5.)
    raw = torch.randn(2, 256, dtype=torch.complex64)
    reference = .77 * raw + .25 * torch.randn_like(raw)
    waves, info = probe.delivered_axis_readouts(model, raw, reference, None)
    rows = dict(zip(plan.modes, waves, strict=True))
    learned = model._restore(raw, capture=True)
    torch.testing.assert_close(rows["learned"], learned.restored, rtol=0, atol=0)
    first_alpha = float(learned.stages[0].solve_relaxation[0, 0])
    full = model._restore(raw, fixed_solve_relaxation=(first_alpha, 1.))
    torch.testing.assert_close(rows["second_full"], full.restored, atol=2e-6, rtol=2e-6)
    prior = rows["second_prior"]
    learned_dose = probe.packet_norm(rows["learned"] - prior)
    full_dose = probe.packet_norm(rows["second_full"] - prior)
    torch.testing.assert_close(probe.packet_norm(rows["known_direction_same_dose"] - prior), learned_dose)
    torch.testing.assert_close(probe.packet_norm(rows["known_direction_full_dose"] - prior), full_dose)
    assert all(info["exact_same_dose_count"])
    assert all(info["exact_full_dose_count"])
    assert all(.05 <= x <= 1.5 for x in info["learned_best_step_amount"])
    same_prior = learned.stages[1].trajectory[-2]
    _, no_step = probe.delivered_axis_readouts(model, raw, same_prior, None)
    torch.testing.assert_close(torch.tensor(no_step["learned_best_step_amount"]), torch.full((2,), .05))


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_receiver_dose_controls_scale_live_updates_without_changing_the_frozen_model(length):
    torch.manual_seed(133)
    plan = probe.diagnostic(probe.RECEIVER_DOSE_RUN)
    cfg = probe.protocol.recipe_for(RECIPE, probe.protocol.TRIALS[plan.parent][plan.arm])
    model = ObservationGainRestorer(cfg["model"])
    model.stage.innovation_gain.net[-1].bias.fill_(-.25)
    model.stage.direction.bias.fill_(.20)
    raw = torch.randn(1, length, dtype=torch.complex64)
    original = model._restore(raw, capture=True)
    gain = probe.fractional_receiver_restore(model, raw, .5, 1.)
    solve = probe.fractional_receiver_restore(model, raw, 1., .5)
    both = probe.fractional_receiver_restore(model, raw, .5, .5)
    prior, full = original.stages[0].trajectory[1:]
    gain_prior, gain_full = gain.stages[0].trajectory[1:]
    torch.testing.assert_close(gain.stages[0].innovation_edit, .5 * original.stages[0].innovation_edit)
    torch.testing.assert_close(gain.stages[0].noise, original.stages[0].noise, rtol=0, atol=0)
    torch.testing.assert_close(solve.stages[0].trajectory[2], torch.lerp(prior, full, .5))
    torch.testing.assert_close(both.stages[0].trajectory[2], torch.lerp(gain_prior, gain_full, .5))
    assert not torch.allclose(solve.stages[1].trajectory[1], original.stages[1].trajectory[1])
    torch.testing.assert_close(model(raw), original.restored, atol=0, rtol=0)
    assert not torch.allclose(both.restored, original.restored)
