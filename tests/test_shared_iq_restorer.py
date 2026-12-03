import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main.shared_iq_practical import capture_origins, practical_block
from experiments.pamf_lora_main.shared_iq_restorer import (
    LocalSpectralPrior, ShortReceiveAction,
    ModulatedAction, PacketTiming, PhaseProposal, PhaseReceiveAction, ReceiveAction, SharedIQRestorer, TimedReceiveAction,
    apply_precision, channels,
    delay_wave, observation_precision, periodic_innovation, power, proximal,
)
from experiments.pamf_lora_main.shared_iq_restorer_source import (
    GPUS, MODES, RECIPE, VIEWS, combine_receiver_pairs, overlap, prior, score_result,
)
from experiments.pamf_lora_main.shared_iq_restorer_source import smoke, source_iq_tensor
from experiments.pamf_lora_main.shared_iq_restorer_train import (
    capture_timing_target, carrier_frame, fit, objective, opposing_fraction, paired_carrier_offset, paired_margin_target, partition,
    teacher_margin_loss, waveform_damage,
)


class SharedIQRestorationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.recipe = read(RECIPE)

    def test_native_identity_and_complete_gradient(self):
        for width in (256, 8192):
            torch.manual_seed(37)
            model = SharedIQRestorer(self.recipe["model"])
            clean = torch.randn((2, width), dtype=torch.complex64)
            disturbed = clean + .3 * torch.randn_like(clean)
            torch.testing.assert_close(model(channels(disturbed)), channels(model(disturbed)))
            self.assertLess(float(power(model(disturbed).detach()-disturbed).max().sqrt()), .02)
            loss, _ = objective(model, clean, disturbed, self.recipe["loss"])
            loss.backward()
            for module in model.children():
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
                self.assertGreater(sum(float(p.grad.square().sum()) for p in module.parameters()), 0.)
            diag = model.restore(disturbed, transport=True)
            for stage in diag.stages:
                self.assertGreater(float(power(stage.spectral.detach()).max()), 0.)
                self.assertGreater(float(power(stage.retained.detach()).max()), 0.)
            single = model(disturbed[:1])
            torch.testing.assert_close(single, model(disturbed)[:1], atol=1e-6, rtol=1e-5)

    def test_real_adjoint(self):
        a = ReceiveAction(*(torch.randn((3, 1), dtype=torch.complex64) for _ in range(4)))
        x, y = (torch.randn((3, 257), dtype=torch.complex64) for _ in range(2))
        torch.testing.assert_close((a.apply(x).conj() * y).real.sum(1), (x.conj() * a.adjoint(y)).real.sum(1))

    def test_shifted_complex_channel_uses_exact_adjoint_and_no_wrap(self):
        torch.manual_seed(81)
        x, y = (torch.randn((3, 256), dtype=torch.complex64) for _ in range(2))
        gate = torch.tensor([[0.], [1.], [1.]])
        timing = PacketTiming(gate, gate, 24)
        channel = ReceiveAction(*(torch.randn((3, 1), dtype=x.dtype) for _ in range(4)))
        action = TimedReceiveAction(channel, timing)
        torch.testing.assert_close((action.apply(x).conj()*y).real.sum(1),
                                   (x.conj()*action.adjoint(y)).real.sum(1), atol=2e-5, rtol=1e-5)
        delayed = delay_wave(x, 24)
        torch.testing.assert_close(delayed[:, :24], x[:, 1:25].flip(-1))
        torch.testing.assert_close(timing.advance(delayed)[1:, :-24], x[1:, :-24])
        same_origin = torch.cat((x[:1], delayed[1:]))
        torch.testing.assert_close(capture_timing_target(x, same_origin, 24), gate.bool())
        moved = proximal(x, y, action, .55, 2)
        self.assertTrue(bool((power(moved-x)+.55*power(action.apply(moved)-y)
                              < .55*power(action.apply(x)-y)).all()))

    def test_phase_coordinates_preserve_the_timed_receive_solve(self):
        torch.manual_seed(82)
        x, y = (torch.randn((3, 256), dtype=torch.complex64) for _ in range(2))
        gate = torch.tensor([[0.], [1.], [1.]])
        channel = ReceiveAction(*(torch.randn((3, 1), dtype=x.dtype) for _ in range(4)))
        action = TimedReceiveAction(channel, PacketTiming(gate, gate, 24))
        phase = torch.randn_like(x.real)
        rotation = torch.polar(torch.ones_like(phase), phase)
        rotated = PhaseReceiveAction(action, rotation)
        torch.testing.assert_close(rotated.apply(x * rotation), action.apply(x))
        torch.testing.assert_close((rotated.apply(x).conj() * y).real.sum(1),
                                   (x.conj() * rotated.adjoint(y)).real.sum(1), atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(proximal(x * rotation, y, rotated, .55, 2),
                                   rotation * proximal(x, y, action, .55, 2), atol=2e-6, rtol=1e-5)

    @torch.no_grad()
    def test_phase_and_residual_have_distinct_edit_bounds_on_native_iq(self):
        torch.manual_seed(83)
        model = SharedIQRestorer(self.recipe["model"])
        torch.nn.init.constant_(model.damage.net[-1].bias, 0.0)
        torch.nn.init.constant_(model.timing.net[-1].bias, -4.0)
        for layer in model.phase:
            torch.nn.init.zeros_(layer.net[-1].weight)
            torch.nn.init.constant_(layer.net[-1].bias, .6)
        x = torch.randn((2, 256), dtype=torch.complex64)
        result = model.restore(x, omit="timing", transport=True)
        torch.testing.assert_close(result.action.rotation.abs(), torch.ones_like(x.real))
        self.assertGreater(float(power(result.restored - x).sqrt().min()), .6)
        relative = (power(result.restored - x * result.action.rotation) / power(x)).sqrt()
        self.assertTrue(bool((relative <= result.edit_limit+1e-6).all()))
        self.assertTrue(all(float(power(s.phase_transport[2]).min()) > .01 for s in result.stages))
        bypass = model.restore(x, omit="phase")
        self.assertIsInstance(bypass.action, TimedReceiveAction)
        self.assertLess(float(power(bypass.restored - x).sqrt().max()), .04)
        additive = model.restore(x, omit="phase_frame")
        self.assertIsInstance(additive.action, TimedReceiveAction)
        additive_edit = (power(additive.restored - x) / power(x)).sqrt()
        transported_edit = (power(result.restored - x) / power(x)).sqrt()
        self.assertTrue(bool((additive_edit <= additive.edit_limit+1e-6).all()))
        self.assertTrue(bool((transported_edit > additive.edit_limit).all()))

    def test_timing_and_residual_deploy_on_the_same_native_grid(self):
        torch.manual_seed(87)
        model = SharedIQRestorer(self.recipe["model"]).eval()
        torch.nn.init.constant_(model.timing.net[-1].bias, 2)
        torch.nn.init.constant_(model.damage.net[-1].bias, 2)
        for width in (256, 8192):
            raw = torch.randn((2, width), dtype=torch.complex64)
            restored = model.restore(raw)
            self.assertTrue(bool((restored.timing.gate == 1).all()))
            anchor = delay_wave(raw, -24) * restored.action.rotation
            relative = (power(restored.restored-anchor)/power(anchor)).sqrt()
            self.assertTrue(bool((relative.detach() <= restored.edit_limit+1e-6).all()))
            self.assertGreater(float(power(restored.restored-raw).sqrt().detach().min()), .3)
            disabled = model.restore(raw, omit="timing")
            self.assertIsNone(disabled.timing)
            torch.testing.assert_close(model(channels(raw)), channels(restored.restored))

    def test_phase_proposal_preserves_magnitude_and_damage_controls_clean(self):
        torch.manual_seed(97)
        raw = torch.randn((3, 256), dtype=torch.complex64)
        zeros = torch.zeros_like(raw)
        proposal = PhaseProposal(12, 24, 1.4)
        torch.nn.init.constant_(proposal.net[-1].bias, .8)
        rotated = proposal(raw, zeros, torch.ones((3, 1)))
        torch.testing.assert_close(torch.fft.fft(rotated, norm="ortho").abs(),
                                   torch.fft.fft(raw, norm="ortho").abs(), atol=1e-6, rtol=1e-5)
        self.assertGreater(float(power(rotated-raw).mean().detach()), .1)
        temporal_phase = PhaseProposal(12, 24, 1.4, domain="time")
        temporal_phase.load_state_dict(proposal.state_dict(), strict=True)
        rotated_time = temporal_phase(raw, zeros, torch.ones((3, 1)))
        torch.testing.assert_close(rotated_time.abs(), raw.abs())
        self.assertGreater(float(power(rotated_time-raw).mean().detach()), .1)
        self.assertLess(float(waveform_damage(1.3j*raw, raw).max()), .001)
        self.assertEqual(float(waveform_damage(zeros, zeros).max()), 0.)
        self.assertGreater(float(waveform_damage(raw + torch.randn_like(raw), raw).mean()), .3)
        model = SharedIQRestorer(self.recipe["model"]).eval()
        torch.nn.init.constant_(model.timing.net[-1].bias, 4)
        torch.nn.init.constant_(model.damage.net[-1].bias, -7)
        protected = model.restore(raw)
        self.assertTrue(bool((protected.timing.gate == 0).all()))
        self.assertTrue(bool((model.restore(raw, omit="budget").timing.gate == 1).all()))
        self.assertLess(float(protected.edit_limit.max()), .032)
        anchor = raw * protected.action.rotation
        self.assertTrue(bool(((power(protected.restored-anchor)/power(raw)).sqrt() <= protected.edit_limit+1e-6).all()))

    def test_clean_damage_weight_only_changes_the_supervision(self):
        torch.manual_seed(101)
        guarded = SharedIQRestorer(self.recipe["model"])
        config = copy.deepcopy(self.recipe["model"])
        config["repair"].pop("clean_weight")
        baseline = SharedIQRestorer(config)
        baseline.load_state_dict(guarded.state_dict())
        clean = torch.randn((2, 256), dtype=torch.complex64)
        observed = clean + .4 * torch.randn_like(clean)
        torch.testing.assert_close(guarded(observed), baseline(observed))
        weights = self.recipe["loss"]
        _, strong = objective(guarded, clean, observed, weights)
        _, weak = objective(baseline, clean, observed, weights)
        extra = (self.recipe["model"]["repair"]["clean_weight"] - 2.) * guarded.restore(clean).damage.square().mean()
        torch.testing.assert_close(strong["damage"] - weak["damage"], extra)
        for name in strong.keys() - {"damage"}:
            torch.testing.assert_close(strong[name], weak[name])

    def test_direct_supervision_only_updates_the_phase_proposals(self):
        torch.manual_seed(103)
        model = SharedIQRestorer(self.recipe["model"])
        clean = torch.randn((3, 256), dtype=torch.complex64)
        observed = clean * torch.polar(torch.ones(256), .6 * torch.linspace(-1., 1., 256))
        collected = model.restore(observed, supervise_phase=True)
        torch.testing.assert_close(collected.restored, model(observed))
        _, terms = objective(model, clean, observed, self.recipe["loss"], waveform_reference=clean)
        terms["phase_supervision"].backward()
        for name, module in model.named_children():
            gradients = [p.grad for p in module.parameters()]
            if name == "phase":
                self.assertTrue(all(g is not None and bool(g.isfinite().all()) for g in gradients))
                self.assertGreater(sum(float(g.square().sum()) for g in gradients), 0.)
            else:
                self.assertTrue(all(g is None for g in gradients))
        output = model.restore(observed, transport=True)
        self.assertTrue(all(len(stage.phase_transport) == 3 for stage in output.stages))
        self.assertTrue(all(bool(edit.isfinite().all()) for stage in output.stages for edit in stage.phase_transport))

    def test_timing_only_supervision_preserves_forward_and_updates_timing(self):
        torch.manual_seed(89)
        model = SharedIQRestorer(self.recipe["model"])
        joint = SharedIQRestorer(dict(self.recipe["model"], timing_only_supervision=False))
        joint.load_state_dict(model.state_dict())
        x = torch.randn((5, 256), dtype=torch.complex64)
        delayed = delay_wave(x, 24)
        torch.testing.assert_close(model(delayed), joint(delayed))
        params = tuple(model.timing.parameters())
        gradients = torch.autograd.grad(power(model(delayed)).mean(), params, allow_unused=True)
        self.assertTrue(all(value is None for value in gradients))
        cfg = copy.deepcopy(self.recipe)
        cfg["optimizer"].update(steps=2, effective_batch=5)
        _, proof = fit("coupled", cfg, x, torch.stack((x + .1j, delayed + .1j)), 5, 5, 37,
                       waveform_reference=torch.stack((x, delayed)))
        self.assertGreater(proof["initial_gradient_norms"]["timing"], 0.)
        for step in proof["loss_log"]:
            self.assertAlmostEqual(step["timing_lr"], 12 * step["lr"])

    def test_modulated_action_adjoint_and_proximal_descent(self):
        torch.manual_seed(47)
        x, y, w = (torch.randn((3, 257), dtype=torch.complex64) for _ in range(3))
        a = ModulatedAction(torch.randn((3, 1), dtype=torch.complex64),
                            .1 * torch.randn((3, 8), dtype=torch.complex64),
                            .1 * torch.randn((3, 1), dtype=torch.complex64), w)
        torch.testing.assert_close((a.apply(x).conj() * y).real.sum(1),
                                   (x.conj() * a.adjoint(y)).real.sum(1), atol=1e-5, rtol=1e-5)
        moved = proximal(x, y, a, .55, 2)
        self.assertTrue(bool((power(moved - x) + .55 * power(a.apply(moved) - y)
                              < .55 * power(a.apply(x) - y)).all()))

    def test_modulated_action_ablation_is_finite_and_has_an_effect(self):
        torch.manual_seed(73)
        model = SharedIQRestorer(dict(self.recipe["model"], action_knots=8))
        for width in (256, 8192):
            native = torch.randn((2, width), dtype=torch.complex64)
            full = model.restore(native).restored
            for disabled in ("wide", "drift"):
                reduced = model.restore(native, omit=disabled).restored
                self.assertTrue(bool(torch.isfinite(reduced).all()))
                self.assertFalse(torch.equal(full, reduced))

    def test_frequency_precision_normalization_and_weighted_proximal(self):
        torch.manual_seed(65)
        for width in (256, 8192):
            x, y = (torch.randn((2, width), dtype=torch.complex64) for _ in range(2))
            precision = observation_precision(y, 64, .90)
            self.assertTrue(bool(((precision >= .10) & (precision <= 1.90)).all()))
            torch.testing.assert_close(precision.mean(dim=-1), torch.ones(2))
            torch.testing.assert_close((x.conj()*apply_precision(y, precision)).sum(-1),
                                       (apply_precision(x, precision).conj()*y).sum(-1), atol=5e-5, rtol=2e-5)
            a = ReceiveAction(torch.ones_like(x), torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x))
            solution = proximal(x, y, a, .55, 12, precision)
            fp, fo = (torch.fft.fft(z, norm="ortho") for z in (x, y))
            exact = torch.fft.ifft((fp+.55*precision*fo)/(1+.55*precision), norm="ortho")
            torch.testing.assert_close(solution, exact, atol=5e-6, rtol=1e-5)

    def test_shared_distortion_and_edit_guard(self):
        local_code = Path(__file__).resolve().parents[1] / "code"
        for width, rates in ((256, (25_000_000, 2_462_000_000)), (8192, (1_000_000, 868_100_000))):
            raw = torch.randn((2, width), dtype=torch.complex64)
            cfg = self.recipe["disturbance"]
            y = np.asarray(raw.tolist(), dtype=np.complex64)
            ids, rx = ("a", "b"), ("rx1", "rx2")
            with patch.object(sys, "path", [str(local_code), *sys.path]):
                from leo_practical.channel import Config

                first, aligned_reference = practical_block(y, ids, rx, "practical_low_urban", 0, *rates, cfg)
                reversed_rows, _ = practical_block(y[::-1], ids[::-1], rx[::-1], "practical_low_urban", 0, *rates, cfg)
                delayed, delayed_reference = practical_block(y, ids, rx, "practical_low_urban", 0, *rates, cfg, True)
                delay = Config(fs_hz=rates[0], fc_hz=rates[1]).fractional_delay_half_length
            self.assertEqual(first.shape, y.shape)
            self.assertEqual(first.dtype, y.dtype)
            np.testing.assert_array_equal(first, reversed_rows[::-1])
            self.assertEqual(delayed.shape, y.shape)
            np.testing.assert_array_equal(delayed[:, delay:], first[:, :-delay])
            np.testing.assert_array_equal(delayed_reference[:, delay:], aligned_reference[:, :-delay])
            np.testing.assert_array_equal(delayed_reference[:, :delay], aligned_reference[:, 1:delay + 1][:, ::-1])
            self.assertGreater(float(np.linalg.norm(first - delayed)), 0.1)
            settings = self.recipe["model"]
            model = SharedIQRestorer(settings)
            for p in model.parameters():
                torch.nn.init.constant_(p, 1.)
            result = model.restore(raw, omit="timing")
            relative = (power(result.restored - raw * result.action.rotation) / power(raw)).sqrt()
            self.assertTrue(bool((relative.detach() <= result.edit_limit+1e-6).all()))

    def test_every_physical_packet_has_one_capture_per_origin(self):
        rx = np.repeat(np.arange(5), 16)
        mask = capture_origins(rx, 2026120331)
        np.testing.assert_array_equal(mask.sum(axis=0), np.ones(len(rx)))
        np.testing.assert_array_equal(mask.reshape(2, 5, -1).sum(axis=-1), np.full((2, 5), 8))

    def test_source_fit_with_native_numpy_bridge_unavailable(self):
        values = np.broadcast_to(np.array([1 + 2j, 3 - 4j] * 8, dtype=np.complex64), (5, 16))
        cfg = copy.deepcopy(self.recipe)
        cfg["optimizer"].update(steps=1, effective_batch=5)
        with patch.object(torch, "from_numpy", side_effect=TypeError("expected np.ndarray (got numpy.ndarray)")):
            clean = source_iq_tensor(values)
            self.assertEqual(clean.tolist(), values.tolist())
            disturbed = source_iq_tensor(np.stack((values * .75, values * .8)))
            paired = source_iq_tensor(np.stack((values, np.roll(values, 1, axis=-1))))
            _, evidence = fit("coupled", cfg, clean, disturbed, 5, 5, 37, waveform_reference=paired)
        self.assertEqual(evidence["physical_packets_sampled"], 5)

    def test_smoke_supports_legacy_versioned_frozen_reader(self):
        # Parameters created under inference_mode lack the version used by the legacy reader.
        def reader(*_, **__):
            parameter = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
            parameter._version
            return lambda x: (x.real[:, :10] + parameter)

        from experiments.pamf_lora_main import shared_iq_restorer_source as runner
        observed = np.ones((2, 8192), dtype=np.complex64)
        sample = source_iq_tensor(observed)
        with (patch.object(runner, "source_iq_tensor", return_value=sample),
              patch.object(torch.nn.Module, "cuda", lambda self: self),
              patch.object(runner, "training_recognizer", reader),
              patch.object(runner.route.joint, "source_teacher", reader),
              patch.dict(runner.prior.lag.parent.gain.validation.CLASSES_PER_SIDE, lora=10)):
            smoke({}, "lora", self.recipe["model"], observed)

    def test_source_sampling_and_score(self):
        selected, views = partition(np.arange(40), np.repeat(np.arange(5), 8), 6, 7)
        self.assertEqual(len(np.unique(selected)), 30)
        self.assertTrue(np.all(views[0] != views[1]))
        self.assertTrue(np.isin(views[1], (2, 5)).all())
        with self.assertRaises(ValueError):
            partition(np.array([0, 0]), np.array([0, 0]), 1, 7)
        self.assertTrue(callable(overlap.load_scene))
        self.assertTrue(set(VIEWS) <= set(prior.stage.VIEWS))
        self.assertEqual(len({gpu for values in GPUS.values() for gpu in values}), 2)
        cfg = copy.deepcopy(self.recipe)
        cfg["source_screen"]["draws"] = 20
        pred = np.zeros((len(VIEWS), len(MODES), 5), dtype=np.int16)
        results = score_result(np.zeros(5), np.arange(5), np.arange(5), pred,
                               np.zeros((3, 1 + len(MODES) - 4, 5)), np.zeros((3, 2, 3, 5)), cfg)
        self.assertFalse(results["passes"])
        self.assertEqual(results["scenes"]["clean"]["coupled"]["paired"]["raw"]["net"], 0)

    def test_periodic_hint_phase_alignment_and_weight_identical_ablation(self):
        torch.manual_seed(43)
        model = SharedIQRestorer(dict(self.recipe["model"], periodic_innovation=True))
        reference = SharedIQRestorer(self.recipe["model"])
        reference.load_state_dict(model.state_dict(), strict=True)
        for width in (256, 8192):
            native = torch.randn((2, 32), dtype=torch.complex64).repeat(1, width // 32)
            torch.testing.assert_close(periodic_innovation(native), torch.zeros_like(native), atol=2e-6, rtol=0.)
            torch.testing.assert_close(periodic_innovation(torch.zeros_like(native)), torch.zeros_like(native))
            noisy = native + .7 * torch.randn_like(native)
            hint = periodic_innovation(noisy)
            self.assertTrue(bool(((native - noisy).conj() * hint).real.mean() > 0))
            torch.testing.assert_close(model.restore(noisy, omit="repeat").restored, reference(noisy))
            self.assertFalse(torch.equal(model(noisy), reference(noisy)))

    def test_matched_teacher_training_keeps_reference_and_gradients_separate(self):
        torch.manual_seed(11)
        clean = torch.randn((5, 32), dtype=torch.complex64)
        disturbed = torch.stack((clean + .4j, clean + .35))
        cfg = copy.deepcopy(self.recipe)
        cfg["optimizer"].update(steps=1, effective_batch=5)
        cfg["teacher"].pop("paired_decision_agreement")
        cfg["teacher"].pop("canonical_pair_admission", None)
        cfg["teacher"].pop("paired_margin_cap")
        parameter = torch.tensor(8.)

        def classifier(x):
            mean = x.real.mean(-1)
            return torch.stack((parameter + mean, -mean), dim=1)

        paired = torch.stack((clean, clean))
        waveform, control = fit("coupled", cfg, clean, disturbed, 5, 5, 37, waveform_reference=paired)
        guided, evidence = fit("coupled", cfg, clean, disturbed, 5, 5, 37, reader=classifier,
                               waveform_reference=paired)
        self.assertEqual(control["parameters"], evidence["parameters"])
        self.assertEqual(control["teacher_forward_packets"], 0)
        self.assertEqual(evidence["teacher_forward_packets"], 15)
        self.assertEqual(evidence["teacher_qualified_disturbed_draws"], 5)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(waveform.parameters(), guided.parameters(), strict=True)))

    def test_teacher_admission_does_not_reassign_wrong_origin_or_clean(self):
        clean = torch.ones((5, 32), dtype=torch.complex64)
        disturbed = torch.stack((clean + .4j, clean + .35))
        shifted = clean * (1 - 2 * (torch.arange(32) % 2))
        cfg = copy.deepcopy(self.recipe)
        cfg["optimizer"].update(steps=1, effective_batch=5)

        def classifier(x):
            polarity = 8 * (2 * x.mean(-1).abs() - 1)
            return torch.stack((polarity, -polarity), dim=1)

        _, evidence = fit("coupled", cfg, clean, disturbed, 5, 5, 37, reader=classifier,
                          waveform_reference=torch.stack((clean, shifted)))
        self.assertEqual(evidence["teacher_qualified_source_packets"], 5)
        self.assertEqual(evidence["teacher_qualified_views"], [5, 0])
        self.assertEqual(evidence["teacher_paired_reference_forward_packets"], 10)
        self.assertEqual(evidence["teacher_raw_disturbed_forward_packets"], 10)
        self.assertEqual(evidence["teacher_margin_preserve_views"], [5, 0])
        self.assertEqual(evidence["teacher_margin_correct_views"], [0, 0])
        self.assertEqual(evidence["teacher_forward_packets"], 35)
        self.assertEqual(evidence["disturbed_view_draws"], 5)

    def test_paired_margin_preserves_correct_and_repairs_wrong_admitted_rows(self):
        clean = torch.tensor([[2., 0., -1.], [0., 3., 2.], [-1., 3., 1.]])
        disturbed = torch.tensor([[[.5, 0., -1.], [0., .5, 1.], [0., -1., 1.]]])
        desired = paired_margin_target(clean, disturbed, 1.)
        torch.testing.assert_close(desired, torch.tensor([[.5, 1., 1.]]))
        restored = disturbed[0].clone().requires_grad_()
        loss = teacher_margin_loss(restored, clean.argmax(-1), desired[0], torch.tensor([True, True, False]))
        loss.backward()
        torch.testing.assert_close(restored.grad * 3, torch.tensor([[0., 0., 0.], [0., -1., 1.], [0., 0., 0.]]))

    def test_paired_carrier_frame_keeps_clean_and_recovers_native_phase_ramps(self):
        torch.manual_seed(23)
        for size in (256, 8192):
            reference = torch.randn(3, size, dtype=torch.complex64)
            expected = torch.tensor([[0.], [12.25], [-9.5]]) / size
            observed = carrier_frame(reference, expected) * torch.exp(torch.tensor(.42j))
            estimated = paired_carrier_offset(observed, reference, 64, .03)
            torch.testing.assert_close(estimated, expected, atol=0., rtol=0.)
            torch.testing.assert_close(carrier_frame(reference, estimated).abs(), reference.abs())

    @torch.no_grad()
    def test_carrier_equivalent_damage_only_changes_damage_supervision(self):
        clean = torch.ones(2, 256, dtype=torch.complex64)
        offset = torch.tensor([[10.], [-10.]]) / clean.shape[-1]
        observed = carrier_frame(clean, offset)
        model = SharedIQRestorer(self.recipe["model"])
        _, original = objective(model, clean, observed, self.recipe["loss"], carrier_offset=offset)
        _, equivalent = objective(model, clean, observed, self.recipe["loss"], carrier_offset=offset,
                                  damage_in_carrier_frame=True)
        self.assertLess(float(equivalent["damage"]), float(original["damage"]))
        for key in original.keys() - {"damage"}:
            torch.testing.assert_close(original[key], equivalent[key], atol=0., rtol=0.)

    @torch.no_grad()
    def test_local_spectral_prior_inverts_overlap_on_native_and_partial_frames(self):
        prior = LocalSpectralPrior(8, (64, 256))
        head = prior.net[-1]
        head.weight.zero_()
        head.bias.zero_()
        head.bias[0] = torch.atanh(torch.tensor(.5))
        for length in (31, 256, 297, 8192):
            x = torch.randn(2, length, dtype=torch.complex64)
            zero = torch.zeros_like(x)
            torch.testing.assert_close(prior(x, x, zero), .5 * x, atol=1e-6, rtol=1e-6)

    def test_local_spectral_prior_transports_complex_rotation_and_gradients(self):
        torch.manual_seed(41)
        prior = LocalSpectralPrior(8, (64, 256))
        iq = torch.randn(3, 2, 297, dtype=torch.complex64)
        z = torch.exp(torch.tensor(1.51j))
        output = prior(*iq)
        torch.testing.assert_close(prior(*(iq * z)), output * z, atol=1e-6, rtol=1e-5)
        power(output).mean().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
                            for p in prior.parameters()))

    def test_teacher_admission_compares_delayed_reference_in_canonical_frame(self):
        cfg = copy.deepcopy(self.recipe)
        cfg["optimizer"].update(steps=1, effective_batch=5)
        cfg["teacher"]["canonical_pair_admission"] = True
        lag = cfg["model"]["timing_delay"]
        clean = torch.ones((5, 64), dtype=torch.complex64)
        clean[:, lag] = -1.
        delayed = delay_wave(clean, lag)
        paired = torch.stack((clean, delayed))
        disturbed = paired + .3j

        def classifier(x):
            lead = 8. * x[:, 0].real
            return torch.stack((lead, -lead), dim=1)

        _, before = fit("coupled", dict(cfg, teacher=dict(cfg["teacher"], canonical_pair_admission=False)),
                        clean, disturbed, 5, 5, 51, reader=classifier, waveform_reference=paired)
        _, after = fit("coupled", cfg, clean, disturbed, 5, 5, 51, reader=classifier, waveform_reference=paired)
        self.assertEqual(before["teacher_qualified_views"], [5, 0])
        self.assertEqual(after["teacher_qualified_views"], [5, 5])
        self.assertEqual(before["teacher_forward_packets"], after["teacher_forward_packets"])

    def test_short_receiver_exact_adjoint_and_no_packet_wrap(self):
        torch.manual_seed(23)
        x, y = torch.randn(2, 2, 251, dtype=torch.complex64)
        taps = torch.zeros((2, 512), dtype=torch.complex64)
        taps[:, 0] = 1.
        stationary = ShortReceiveAction(torch.fft.fft(taps), 12, .2)
        torch.testing.assert_close(stationary.inverse(x), x)
        taps[:, 1] = .3 + .15j
        taps[:, -2] = .12
        stationary = ShortReceiveAction(torch.fft.fft(taps), 12, .2)
        torch.testing.assert_close((stationary.apply(x).conj() * y).sum(-1),
                                   (x.conj() * stationary.adjoint(y)).sum(-1))
        pulse = torch.zeros_like(x)
        pulse[:, -1] = 1.
        torch.testing.assert_close(stationary.apply(pulse)[:, :2], torch.zeros_like(pulse[:, :2]))

    def test_expanding_pairs_keeps_views_and_receiver_rows_aligned(self):
        base = torch.arange(2 * 6 * 5).reshape(2, 6, 5)
        extra = (100 + torch.arange(2 * 6 * 5)).reshape(2, 6, 5)
        expanded = combine_receiver_pairs(base, extra, 3)
        for receiver in range(3):
            base_rows = slice(2 * receiver, 2 * receiver + 2)
            first = slice(4 * receiver, 4 * receiver + 2)
            second = slice(4 * receiver + 2, 4 * receiver + 4)
            torch.testing.assert_close(expanded[:, first], base[:, base_rows])
            torch.testing.assert_close(expanded[:, second], extra[:, base_rows])

    def test_proposal_gradient_projection_is_bounded_and_uses_accumulated_direction(self):
        task = [torch.tensor([2., 0.]), torch.tensor([0., 1.])]
        wave = [torch.tensor([-1., 2.]), torch.tensor([0., -.5])]
        fraction = opposing_fraction(wave, task, 1.)
        self.assertEqual(float(fraction), .5)
        self.assertEqual(float(opposing_fraction(task, task, 1.)), 0.)
        self.assertEqual(float(opposing_fraction(wave, [t * 0. for t in task], 1.)), 0.)
        self.assertEqual(float(opposing_fraction([w * 10. for w in wave], task, 1.)), 1.)
