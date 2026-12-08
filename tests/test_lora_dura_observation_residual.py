import pytest
import torch

from experiments.pamf_lora_main.w24_native_dura import NativeDura
from experiments.pamf_lora_main.w24_observation_residual import (
    ChirpObservationResidual, ObservationResidual, PeerWienerObservationResidual, WienerSlowPhaseRefinement,
    anchor_projection, keep_low_noise,
)
from experiments.pamf_restoration.models import pair


def test_residual_initially_identity_and_learns_complex_noise():
    model = ObservationResidual()
    observed = torch.randn(2, 256, dtype=torch.complex64)
    predicted = 0.7j * observed
    noise = model(observed, predicted)
    assert torch.equal(noise, torch.zeros_like(observed))
    objective = (noise - (observed - predicted)).abs().square().mean()
    objective.backward()
    assert model.network[-1].weight.grad.abs().sum() > 0


def test_corrected_observation_reaches_each_solver_but_prior_keeps_raw_iq(monkeypatch):
    class Identity:
        def __call__(self, x):
            return x

        def adjoint(self, x):
            return x

    model = NativeDura()
    observed = torch.randn(1, 8192, dtype=torch.complex64)
    corrected = observed * 0.4j
    prior_inputs, measurements = [], []

    class Prior(torch.nn.Module):
        def forward(self, features):
            prior_inputs.append(features)
            return features[:, :2] * 0

    def solve(_, measured, proposal, variance, *, steps, initial):
        measurements.append(measured)
        return measured

    model.priors = torch.nn.ModuleList([Prior() for _ in range(3)])
    monkeypatch.setattr('experiments.pamf_lora_main.w24_native_dura.weighted_map', solve)
    received = pair(observed)
    coarse = torch.zeros_like(received)
    variance = torch.ones(1)
    base = model.unroll(received, coarse, Identity(), variance)
    off = model.unroll(received, coarse, Identity(), variance, measurement=observed)
    assert torch.equal(base, off)
    outputs = model.unroll(received, coarse, Identity(), variance, measurement=corrected)
    assert torch.equal(outputs, pair(corrected))
    assert all(torch.equal(x, corrected) for x in measurements[-3:])
    assert all(torch.equal(x[:, :2], received) for x in prior_inputs[-3:])
    first_innovation = pair(corrected)
    first_innovation = first_innovation / (first_innovation.square().mean() + 1e-6).sqrt()
    torch.testing.assert_close(prior_inputs[-3][:, 6:8], first_innovation)
    with pytest.raises(ValueError, match='measurement'):
        model.unroll(received, coarse, Identity(), variance, measurement=corrected[:, :-1])


def test_chirp_model_preserves_zero_output_and_can_learn_in_native_coordinates():
    model = ChirpObservationResidual()
    observed = torch.randn(2, 8192, dtype=torch.complex64)
    estimated = model(observed, observed * .8j)
    assert torch.equal(estimated, torch.zeros_like(observed))
    (estimated - observed).abs().square().mean().backward()
    assert model.network[-1].weight.grad.norm() > 0


def test_peer_wiener_retains_coherent_tone_and_reduces_independent_noise():
    model = PeerWienerObservationResidual()
    sample = torch.arange(1024)
    tone = torch.exp(2j * torch.pi * 19 * sample / sample.numel())
    clean = (tone * model.chirp).repeat(8).unsqueeze(0)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(17), dtype=clean.dtype) * .4
    observed = clean + noise
    corrected = observed - model(observed, torch.zeros_like(observed))

    assert (corrected - clean).abs().square().mean() < .5 * noise.abs().square().mean()
    assert (clean.conj() * corrected).mean().abs() > .9
    (corrected - clean).abs().square().mean().backward()
    gradient = model.calibration[-1].weight.grad
    assert torch.isfinite(gradient).all() and gradient.norm() > 0


def test_wiener_component_audit_changes_only_the_named_aperture_coordinates():
    import numpy as np

    from experiments.pamf_lora_main.w24_observation_aperture_audit import CENTER, wiener_component_interventions

    learned = np.ones((1, 8, CENTER + 48), dtype=np.complex64)
    ideal = learned * (2j)
    raw = learned * (-3j)
    center, edges, magnitude, phase, slow, fast, raw_phase = tuple(
        wiener_component_interventions(raw, ideal, learned)
    )

    np.testing.assert_array_equal(center[..., :CENTER], ideal[..., :CENTER])
    np.testing.assert_array_equal(edges[..., :CENTER], learned[..., :CENTER])
    np.testing.assert_array_equal(edges[..., CENTER:], ideal[..., CENTER:])
    np.testing.assert_allclose(magnitude[..., :CENTER], 2, atol=1e-6)
    np.testing.assert_allclose(phase[..., :CENTER], 1j, atol=1e-6)
    np.testing.assert_allclose(slow[..., :CENTER] * fast[..., :CENTER], phase[..., :CENTER], atol=1e-6)
    np.testing.assert_allclose(raw_phase[..., :CENTER], -1j, atol=1e-6)
    for result in (center, magnitude, phase, slow, fast, raw_phase):
        np.testing.assert_array_equal(result[..., CENTER:], learned[..., CENTER:])


def test_wiener_phase_refinement_preserves_native_magnitude_and_freezes_the_parent():
    class MockWiener(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(.25))

        def forward(self, observed, predicted_received):
            return self.scale * observed

    wiener = MockWiener()
    model = WienerSlowPhaseRefinement(wiener)
    observed = torch.randn(1, 8192, generator=torch.Generator().manual_seed(5), dtype=torch.complex64)
    estimate, baseline, log_variance = model.residual_and_baseline(observed, observed)
    torch.testing.assert_close(observed - estimate, baseline, atol=0, rtol=0)
    with torch.no_grad():
        model.refinement['phase'].network[-1].bias.fill_(.3)
    estimate, baseline, log_variance = model.residual_and_baseline(observed, observed)
    corrected = observed - estimate
    torch.testing.assert_close(corrected.abs(), baseline.abs(), atol=3e-7, rtol=1e-6)
    assert not torch.allclose(corrected, baseline)
    ((corrected - baseline).abs().square().mean() + log_variance.square().mean()).backward()
    assert wiener.scale.grad is None
    assert model.refinement['noise'][-1].bias.grad.abs().sum() > 0


def test_slow_wiener_loss_uses_the_smoothed_relative_phase():
    from experiments.pamf_lora_main.w24_observation_anchor_run import slow_wiener_phase_risk

    class IdentityAperture:
        def aperture(self, value):
            return value

    baseline = torch.ones(1, 8, 432, dtype=torch.complex64)
    expected = baseline * (0.8 + 0.6j)
    sign = torch.where(torch.arange(432) % 2 == 0, 1., -1.)
    reference = expected * torch.exp(.1j * sign)
    exact = slow_wiener_phase_risk(IdentityAperture(), expected, baseline, reference)
    unchanged = slow_wiener_phase_risk(IdentityAperture(), baseline, baseline, reference)
    assert exact < .002 and unchanged > .3


def test_anchor_blocks_complex_chirp_gain_and_caps_transverse_edits():
    torch.manual_seed(17)
    measured = torch.randn(2, 8192, dtype=torch.complex64)
    noise = torch.randn_like(measured) * .4
    gain = torch.randn(2, 8, 1, dtype=torch.complex64).expand(-1, -1, 1024).reshape_as(measured)
    proposed = measured + measured * gain
    torch.testing.assert_close(anchor_projection(measured, noise, proposed), measured)
    update = (anchor_projection(measured, noise, 20 * torch.randn_like(measured)) - measured)
    update, base = (v.unflatten(-1, (8, 1024)) for v in (update, measured))
    torch.testing.assert_close((update * base.conj()).mean(-1), torch.zeros_like(base[..., 0]), atol=2e-7, rtol=0)
    assert (update.norm(dim=-1) <= .25 * noise.unflatten(-1, (8, 1024)).norm(dim=-1) + 1e-5).all()
    assert torch.equal(anchor_projection(measured, noise * 0, proposed), measured)


def test_low_noise_bypass_returns_original_iq_exactly():
    raw = torch.randn(2, 8192, dtype=torch.complex64)
    candidate = raw + torch.randn_like(raw)
    actual = keep_low_noise(raw, candidate, torch.tensor([False, True]))
    assert torch.equal(actual[0], raw[0])
    assert torch.equal(actual[1], candidate[1])


@pytest.mark.parametrize('candidate', ['center', 'phase', 'carrier', 'fixed-carrier', 'middle-phase', 'full-phase',
                                       'outer-phase', 'split-outer-phase', 'near-ladder', 'peer-signal-prior',
                                       'solver-amplitude', 'multiscale-phase', 'signature-phase', 'signature-distill',
                                       'signature-channel', 'recovery-channel', 'multiscale-complex', 'solver-received',
                                       'received-unroll', 'spectral-peer'])
def test_formal_scorer_rejects_bad_physical_positions_before_truth_io(tmp_path, candidate):
    import numpy as np
    from experiments.cric_dura_comparison.io import write
    from experiments.pamf_lora_main.w24_observation_anchor_score import (
        CENTER_PHASE_RUN, LIMIT, PER_RX, PHASE_ANCHOR_MODE, PHASE_ANCHOR_RUN, TARGET, TARGET_MODES, TARGET_SEED, VIEWS,
        load_prediction, positions, score,
    )
    from experiments.pamf_lora_main.w24_observation_anchor_run import (
        WIENER_CARRIER_PRIOR_RUN, WIENER_FIXED_CARRIER_PRIOR_RUN, WIENER_FULL_PHASE_RUN, WIENER_MIDDLE_PHASE_RUN,
        WIENER_OUTER_PHASE_RUN, WIENER_SPLIT_OUTER_PHASE_RUN, WIENER_NEAR_LADDER_RUN, WIENER_PEER_SIGNAL_PRIOR_RUN,
        MULTISCALE_PHASE_RUN, SIGNATURE_CHANNEL_RUN, SIGNATURE_DISTILL_RUN, SIGNATURE_PHASE_RUN, SOLVER_AMPLITUDE_RUN,
        RECOVERY_CHANNEL_RUN, MULTISCALE_COMPLEX_RUN, SOLVER_RECEIVED_RUN, RECEIVED_MODES,
        RECEIVED_UNROLL_RUN, RECEIVED_UNROLL_MODES, SPECTRAL_PEER_RUN, SPECTRAL_PEER_MODES,
    )

    run = {'center': CENTER_PHASE_RUN, 'phase': PHASE_ANCHOR_RUN, 'carrier': WIENER_CARRIER_PRIOR_RUN,
           'fixed-carrier': WIENER_FIXED_CARRIER_PRIOR_RUN, 'middle-phase': WIENER_MIDDLE_PHASE_RUN,
           'full-phase': WIENER_FULL_PHASE_RUN, 'outer-phase': WIENER_OUTER_PHASE_RUN,
           'split-outer-phase': WIENER_SPLIT_OUTER_PHASE_RUN, 'near-ladder': WIENER_NEAR_LADDER_RUN,
           'peer-signal-prior': WIENER_PEER_SIGNAL_PRIOR_RUN, 'solver-amplitude': SOLVER_AMPLITUDE_RUN,
           'multiscale-phase': MULTISCALE_PHASE_RUN, 'signature-phase': SIGNATURE_PHASE_RUN,
           'signature-distill': SIGNATURE_DISTILL_RUN, 'signature-channel': SIGNATURE_CHANNEL_RUN,
           'recovery-channel': RECOVERY_CHANNEL_RUN, 'multiscale-complex': MULTISCALE_COMPLEX_RUN,
           'solver-received': SOLVER_RECEIVED_RUN, 'received-unroll': RECEIVED_UNROLL_RUN,
           'spectral-peer': SPECTRAL_PEER_RUN}[candidate]
    modes = TARGET_MODES if candidate == 'center' else (*TARGET_MODES, PHASE_ANCHOR_MODE)
    if candidate == 'solver-received':
        modes += RECEIVED_MODES
    if candidate == 'received-unroll':
        modes += RECEIVED_UNROLL_MODES
    if candidate == 'spectral-peer':
        modes += SPECTRAL_PEER_MODES
    rows = np.stack([positions(i, LIMIT) for i in range(len(TARGET))])
    decisions = np.zeros((len(TARGET), len(VIEWS), len(modes), PER_RX), dtype=np.int16)
    write(tmp_path / 'target-predictions.json', dict(status='PREDICTIONS_FROZEN', run_id=run,
          receivers=list(TARGET), views=list(VIEWS), modes=list(modes), per_receiver=PER_RX,
          population_per_receiver=LIMIT, sample_seed=TARGET_SEED, truth_reads=0,
          activity=np.zeros((len(TARGET), len(VIEWS)), dtype=int).tolist()))
    np.savez(tmp_path / 'target-predictions.npz', decisions=decisions, positions=rows)
    assert load_prediction(tmp_path)[3:] == (run, modes)
    rows[0, 0] = rows[0, 1]
    np.savez(tmp_path / 'target-predictions.npz', decisions=decisions, positions=rows)
    with pytest.raises(ValueError, match='physical IDs'):
        score(tmp_path, tmp_path / 'truth-must-not-open.zip')


def test_matched_noiseless_reference_penalizes_visible_fingerprint_edits():
    from experiments.pamf_lora_main.w24_observation_anchor_run import matched_identity_risk

    class Aperture:
        def aperture(self, values):
            return values[:, ::2]

    quiet = torch.zeros(1, 8, dtype=torch.complex64)
    assert matched_identity_risk(Aperture(), quiet) == 0
    edit = quiet.clone()
    edit[:, 0] = 1j
    edit.requires_grad_()
    risk = matched_identity_risk(Aperture(), edit)
    risk.backward()
    assert edit.grad[0, 0].imag > 0
    assert torch.equal(edit.grad[0, 1:], torch.zeros_like(edit.grad[0, 1:]))


def test_peer_reference_is_cross_fitted_and_does_not_copy_its_own_sample():
    from experiments.pamf_lora_main.w24_observation_residual import peer_reference

    chirp = torch.randn(1, 1, 16, dtype=torch.complex64)
    gains = torch.exp(1j * torch.arange(8))[None, :, None]
    packet = chirp * gains
    expected, strength = peer_reference(packet)
    torch.testing.assert_close(expected, packet, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(strength, torch.ones_like(strength), atol=2e-6, rtol=0)
    changed = packet.clone()
    changed[0, 3, 5] += 100 - 21j
    result, changed_strength = peer_reference(changed)
    assert torch.equal(result[0, 3, 5], expected[0, 3, 5])
    assert torch.equal(changed_strength[0, 3, 5], strength[0, 3, 5])
    zeros = torch.zeros_like(packet)
    assert all(torch.count_nonzero(x) == 0 for x in peer_reference(zeros))


def test_context_audit_holds_measurement_fixed_across_single_replacements(monkeypatch):
    from experiments.pamf_lora_main import w24_observation_context_audit as audit

    raw = torch.full((1, 8192), 4j)
    exact = torch.full_like(raw, 3j)
    noisy = pair(raw)
    quiet = pair(exact)
    coarse = noisy + 1
    clean_coarse = quiet + 2

    class Dura:
        def coarse(self, x):
            assert torch.equal(x, quiet)
            return clean_coarse

        def estimator(self, x, base):
            assert torch.equal(x, quiet)
            return ('all_clean', 3) if base is clean_coarse else ('quiet_only', 2)

    monkeypatch.setattr(audit, 'observation_context', lambda *_: (1, raw, noisy, coarse, 'noisy', 1, raw))
    calls = []

    def capture(dura, seen, initial, action, variance, observed, removed):
        assert torch.equal(observed, exact) and torch.equal(removed, raw - exact)
        calls.append((bool(torch.equal(seen, quiet)), initial is clean_coarse, action, variance))
        return observed

    monkeypatch.setattr(audit, 'anchored_unroll', capture)
    audit.contexts(Dura(), raw, exact)
    assert calls == [(False, True, 'noisy', 1), (False, False, 'quiet_only', 2),
                     (True, False, 'noisy', 1), (True, True, 'all_clean', 3)]


@pytest.mark.parametrize('phase_only', [False, True])
def test_reestimated_restore_uses_only_corrected_iq_for_its_new_context(monkeypatch, phase_only):
    from experiments.pamf_lora_main import w24_observation_anchor_run as experiment

    corrected = torch.randn(2, 8192, dtype=torch.complex64)
    estimate = torch.randn_like(corrected)
    coarse = object()
    action = object()
    variance = object()

    class Dura:
        def estimate(self, received):
            assert torch.equal(received, pair(corrected))
            return coarse, action, variance

    expected_projection = experiment.phase_preserving_projection if phase_only else experiment.anchor_projection

    def solve(_, seen, base, receive_action, measured_variance, measurement, edit, *, projection):
        assert torch.equal(seen, pair(corrected))
        assert (base, receive_action, measured_variance) == (coarse, action, variance)
        assert measurement is corrected and edit is estimate
        assert projection is expected_projection
        return corrected

    monkeypatch.setattr(experiment, 'anchored_unroll', solve)
    if phase_only:
        assert experiment.reestimated_restore(Dura(), corrected, estimate, projection=expected_projection) is corrected
    else:
        assert experiment.reestimated_restore(Dura(), corrected, estimate) is corrected


def test_expanded_training_is_nested_balanced_and_without_cross_view_duplicates():
    import numpy as np
    from experiments.pamf_lora_main.w24_observation_anchor_run import (
        EXPANSION, PER_VIEW, SOURCE, STEPS, VIEWS, training_panel, update_budget,
    )

    receivers = np.repeat(SOURCE, 1000)
    original = training_panel(receivers)
    expanded = training_panel(receivers, expanded=True)
    assert expanded.shape == (len(VIEWS), PER_VIEW * EXPANSION)
    assert np.array_equal(expanded[:, :PER_VIEW], original)
    assert np.unique(expanded).size == expanded.size
    assert all(np.all(np.sum(receivers[expanded] == receiver, axis=1) == expanded.shape[1] // len(SOURCE))
               for receiver in SOURCE)
    assert update_budget({}) == STEPS
    assert update_budget({'expanded_peer': True}) == STEPS * EXPANSION


def test_paired_noise_constraint_respects_capture_scales():
    from experiments.pamf_lora_main.w24_observation_anchor_run import paired_noise_risk

    class Aperture:
        def aperture(self, values):
            return values

    first = torch.tensor([[.3 + .1j, .2j]])
    second = torch.tensor([[.6 + .2j, -.6j]])
    scale = torch.tensor([[.5]])
    aperture = Aperture()
    assert paired_noise_risk(aperture, first, second, first, second, scale) == 0
    assert paired_noise_risk(aperture, first, first, first, second, scale) > 0


def test_aperture_audit_replaces_only_the_named_component():
    import numpy as np
    from experiments.pamf_lora_main.w24_observation_aperture_audit import CENTER, interventions

    raw = np.full((1, 8, 432), 4 + 1j, dtype=np.complex64)
    ideal = np.full_like(raw, -1 + 2j)
    learned = np.full_like(raw, 3 + 4j)
    center, edges, retain_edges, retain_center, magnitude, phase = interventions(raw, ideal, learned)
    np.testing.assert_array_equal(center[..., :CENTER], ideal[..., :CENTER])
    np.testing.assert_array_equal(center[..., CENTER:], learned[..., CENTER:])
    np.testing.assert_array_equal(edges[..., :CENTER], learned[..., :CENTER])
    np.testing.assert_array_equal(edges[..., CENTER:], ideal[..., CENTER:])
    np.testing.assert_array_equal(retain_edges[..., CENTER:], raw[..., CENTER:])
    np.testing.assert_array_equal(retain_center[..., :CENTER], raw[..., :CENTER])
    np.testing.assert_allclose(np.abs(magnitude), np.abs(ideal))
    np.testing.assert_allclose(np.angle(magnitude), np.angle(learned))
    np.testing.assert_allclose(np.abs(phase), np.abs(learned))
    np.testing.assert_allclose(np.angle(phase), np.angle(ideal))


def test_center_phase_risk_ignores_edge_and_well_defined_amplitude_edits():
    from experiments.pamf_lora_main.w24_aperture_noise_audit import CENTER as center_points
    from experiments.pamf_lora_main.w24_observation_anchor_run import center_phase_risk

    class Aperture:
        def aperture(self, values):
            return values.unflatten(-1, (2, center_points + 48))

    reference = torch.ones((1, 2, center_points + 48), dtype=torch.complex64)
    reference[..., 1] = 0
    same_angle = 2 * reference
    same_angle[..., center_points:] = 8j
    same_angle[..., 1] = 3j
    assert center_phase_risk(Aperture(), same_angle.flatten(1), reference.flatten(1)) == 0

    rotated = (same_angle * (1 + 1j)).requires_grad_()
    phase_loss = center_phase_risk(Aperture(), rotated.flatten(1), reference.flatten(1))
    assert phase_loss > 0
    phase_loss.backward()
    assert torch.isfinite(rotated.grad).all()
    assert torch.count_nonzero(rotated.grad[..., center_points:]) == 0
    assert torch.count_nonzero(rotated.grad[..., :center_points]) > 0


def test_phase_preserving_projection_bounds_edits_and_cannot_flip_phase():
    from experiments.pamf_lora_main.w24_observation_residual import phase_preserving_projection

    torch.manual_seed(17)
    measured = torch.randn(2, 8192, dtype=torch.complex64)
    measured[:, 0] = 0
    removed = torch.randn_like(measured)
    proposal = measured + 10 * torch.randn_like(measured)
    projected = phase_preserving_projection(measured, removed, proposal)

    edit = (projected - measured).unflatten(-1, (8, 1024))
    radius = .25 * torch.linalg.vector_norm(removed.unflatten(-1, (8, 1024)), dim=-1)
    assert torch.all(torch.linalg.vector_norm(edit, dim=-1) <= radius + 1e-6)
    assert torch.equal(projected[:, 0], measured[:, 0])
    ratio = projected[:, 1:] / measured[:, 1:]
    assert torch.allclose(ratio.imag, torch.zeros_like(ratio.imag), atol=2e-6)
    assert torch.all(ratio.real >= .5 - 2e-7)
    assert torch.count_nonzero(edit) > 0
    assert torch.equal(phase_preserving_projection(measured, torch.zeros_like(removed), proposal), measured)


def test_local_phase_residual_rotates_with_each_packet():
    from experiments.pamf_lora_main.w24_observation_residual import LocalPhaseObservationResidual

    head = LocalPhaseObservationResidual().eval()
    with torch.no_grad():
        head.network[-1].weight.fill_(.03)
        observed = torch.randn(2, 8192, dtype=torch.complex64)
        predicted = torch.randn_like(observed)
        rotation = torch.exp(1j * torch.tensor([.8, -2.2]))[:, None]
        base = head(observed, predicted)
        rotated = head(rotation * observed, rotation * predicted)
        torch.testing.assert_close(rotated, rotation * base, atol=2e-6, rtol=2e-5)
        assert torch.count_nonzero(base) > 0
        assert torch.count_nonzero(head(torch.zeros_like(observed), predicted)) == 0


def test_phase_detail_oracle_splits_center_shift_and_leaves_edges_unchanged():
    import numpy as np
    from experiments.pamf_lora_main.w24_observation_aperture_audit import CENTER, phase_detail_interventions

    learned = np.full((1, 8, 432), 1 + 2j, dtype=np.complex64)
    points = np.arange(CENTER, dtype=np.float32)
    correction = .4 + .17 * np.cos(points * np.pi)
    ideal = 2 * learned
    ideal[..., :CENTER] *= np.exp(1j * correction)
    full, slow, fast = phase_detail_interventions(ideal, learned)
    for result in (full, slow, fast):
        np.testing.assert_array_equal(result[..., CENTER:], learned[..., CENTER:])
        np.testing.assert_allclose(np.abs(result), np.abs(learned), atol=1e-6)
    np.testing.assert_allclose(full[..., :CENTER], ideal[..., :CENTER] / 2, atol=1e-6)
    np.testing.assert_allclose(slow * fast / learned, full, atol=1e-6)
    assert np.mean(np.abs(slow[..., :CENTER] - full[..., :CENTER])) > .1


def test_slow_phase_observation_residual_only_rotates_the_received_iq():
    from experiments.pamf_lora_main.w24_observation_residual import SlowPhaseObservationResidual

    head = SlowPhaseObservationResidual().eval()
    observed = torch.randn(2, 8192, dtype=torch.complex64)
    predicted = torch.randn_like(observed)
    with torch.no_grad():
        assert torch.count_nonzero(head(observed, predicted)) == 0
        head.network[-1].bias.fill_(.2)
        corrected = observed - head(observed, predicted)
        torch.testing.assert_close(corrected.abs(), observed.abs(), atol=1e-6, rtol=1e-6)
        assert not torch.allclose(corrected, observed)


def test_peer_phase_residual_uses_the_current_peers_angle():
    from experiments.pamf_lora_main.w24_observation_residual import PeerSlowPhaseObservationResidual

    head = PeerSlowPhaseObservationResidual().eval()
    waveform = torch.full((1, 8, 1024), 1 + 1j, dtype=torch.complex64)
    phase = torch.tensor(.3)
    reference = waveform * torch.exp(1j * phase)
    confidence = torch.ones_like(waveform.real)
    with torch.no_grad():
        head.network[-1].bias.fill_(torch.atanh(torch.tensor(.5)))
        corrected = waveform - head.estimate_chirps(waveform, waveform, reference, confidence)
        torch.testing.assert_close(corrected, waveform * torch.exp(.5j * phase))
        assert torch.count_nonzero(head.estimate_chirps(waveform, waveform, waveform, confidence)) == 0


def test_oracle_phase_dose_uses_same_direction_and_retains_w24_edges():
    import numpy as np
    from experiments.pamf_lora_main.w24_observation_aperture_audit import CENTER, oracle_phase_dose

    observed = np.full((1, 8, 432), 2 + 1j, dtype=np.complex64)
    direction = observed * np.exp(.2j)
    ideal = observed * (2 * np.exp(.4j))
    ideal[:, 1] = observed[:, 1] * np.exp(-.4j)
    fixed, oracle = oracle_phase_dose(observed, direction, ideal)
    np.testing.assert_array_equal(oracle[..., CENTER:], observed[..., CENTER:])
    np.testing.assert_allclose(fixed[..., :CENTER], direction[..., :CENTER], atol=1e-6)
    np.testing.assert_allclose(oracle[:, 0, :CENTER], ideal[:, 0, :CENTER] / 2, atol=1e-6)
    np.testing.assert_array_equal(oracle[:, 1, :CENTER], observed[:, 1, :CENTER])


def test_split_observation_uses_only_magnitude_from_the_amplitude_head():
    from experiments.pamf_lora_main.w24_observation_residual import SplitObservationResidual

    class Proposal(torch.nn.Module):
        def __init__(self, scale, angle):
            super().__init__()
            self.gain = scale * torch.exp(1j * torch.tensor(angle))

        def forward(self, observed, _predicted):
            return observed - self.gain * observed

    y = torch.tensor([[1 + 2j, -2 + .4j, 0]])
    combined = SplitObservationResidual(Proposal(.6, -.8), Proposal(.3, .4))
    corrected = y - combined(y, y)
    torch.testing.assert_close(corrected, .6 * y * torch.exp(.4j * torch.ones_like(y.real)))


def test_phase_increment_risk_responds_to_slope_and_ignores_constant_rotation():
    from experiments.pamf_lora_main.w24_observation_anchor_run import phase_increment_risk

    time = torch.arange(384, dtype=torch.float32)
    reference = torch.exp(.2j * time)[None, None, :].expand(2, 8, -1)
    weight = torch.ones_like(reference.real)
    shifted = reference * torch.exp(torch.tensor(.8j))
    assert phase_increment_risk(shifted, reference, weight) < 1e-12

    tilted = (shifted * torch.exp(.01j * time)).requires_grad_()
    risk = phase_increment_risk(tilted, reference, weight)
    assert risk > .01
    risk.backward()
    assert torch.isfinite(tilted.grad).all()


def test_local_peer_reference_tracks_different_receive_phase_in_each_segment():
    from experiments.pamf_lora_main.w24_observation_residual import local_peer_reference, peer_reference

    angle = .2 * torch.arange(8, dtype=torch.float32)[None, :, None]
    chirps = torch.cat((torch.exp(1j * angle).expand(-1, -1, 512),
                        torch.exp(-1j * angle).expand(-1, -1, 512)), dim=-1)
    local, confidence = local_peer_reference(chirps)
    global_reference, _ = peer_reference(chirps)
    inner = torch.cat((torch.arange(128, 384), torch.arange(640, 896)))
    torch.testing.assert_close(local[..., inner], chirps[..., inner], atol=3e-6, rtol=3e-6)
    assert torch.mean((global_reference[..., inner] - chirps[..., inner]).abs()) > .1
    torch.testing.assert_close(confidence[..., inner], torch.ones_like(confidence[..., inner]), atol=3e-6, rtol=3e-6)


def test_independent_observation_averages_use_matching_prefixes():
    import numpy as np
    from experiments.pamf_lora_main.w24_observation_averaging_audit import averaged_views

    views = np.arange(16, dtype=np.float32)[:, None] * np.ones((1, 2), dtype=np.complex64)
    observed = tuple(averaged_views(views))
    assert len(observed) == 4
    for estimate, count in zip(observed, (2, 4, 8, 16), strict=True):
        np.testing.assert_array_equal(estimate, views[:count].mean(axis=0))


def test_paired_center_phase_loss_aligns_independent_views_at_different_scales():
    from experiments.pamf_lora_main.w24_observation_anchor_run import paired_center_phase_risk

    class Aperture:
        def aperture(self, values):
            return values.unflatten(-1, (8, 432))

    clean = torch.ones(2, 8 * 432, dtype=torch.complex64)
    clean[:, 2] = .001
    shifted_first = (2j * clean).requires_grad_()
    shifted_second = (3 * clean).requires_grad_()
    assert paired_center_phase_risk(Aperture(), 2 * clean, .25 * clean, 2 * clean, torch.full((2, 1), 8.)) == 0
    loss = paired_center_phase_risk(Aperture(), shifted_first, shifted_second, clean, torch.full((2, 1), 1 / 3))
    loss.backward()
    assert loss > 0
    assert torch.isfinite(shifted_first.grad).all() and torch.count_nonzero(shifted_first.grad) > 0
    assert torch.isfinite(shifted_second.grad).all() and torch.count_nonzero(shifted_second.grad) > 0


def test_spectral_observation_residual_edits_only_along_the_innovation():
    from experiments.pamf_lora_main.w24_observation_residual import CHIRP_POINTS, SpectralObservationResidual

    head = SpectralObservationResidual().eval()
    y = torch.randn(2, 8192, dtype=torch.complex64)
    expected = torch.randn_like(y)
    with torch.no_grad():
        assert torch.count_nonzero(head(y, expected)) == 0
        head.spectral.gain[-1].bias.fill_(.4)

        def spectrum(x):
            return torch.fft.fft(x.unflatten(-1, (8, CHIRP_POINTS)) * head.chirp.conj(), norm='ortho')

        edit = spectrum(head(y, expected))
        innovation = spectrum(y - expected)
        cross = edit[..., 1:] * innovation[..., 1:].conj()
        assert torch.count_nonzero(edit) > 0
        assert torch.allclose(cross.imag, torch.zeros_like(cross.imag), atol=6e-6)
        assert torch.allclose(edit[..., 0], torch.zeros_like(edit[..., 0]), atol=2e-6)


def test_complex_refinement_preserves_parent_at_initialization_and_can_recover_both_components():
    from experiments.pamf_lora_main.w24_observation_residual import WienerComplexRefinement

    class FrozenPhase(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fraction = torch.nn.Parameter(torch.tensor(.25))

        def residual_and_baseline(self, observed, expected):
            return self.fraction * observed, expected, observed.real.new_zeros(observed.shape[0])

    parent = FrozenPhase()
    head = WienerComplexRefinement(parent)
    observed = head.chirp.repeat(1, 8)
    torch.testing.assert_close(head(observed, observed), .25 * observed, rtol=0, atol=0)

    with torch.no_grad():
        head.refinement[-1].bias.copy_(torch.atanh(torch.tensor([.4, -.2, .2])))
    result = observed - head(observed, observed)
    torch.testing.assert_close(result, (.975 - .1j) * observed, rtol=2e-6, atol=2e-6)
    result.abs().square().mean().backward()
    assert parent.fraction.grad is None and not parent.fraction.requires_grad
    assert torch.all(head.refinement[-1].bias.grad.abs() > 0)


def test_center_magnitude_risk_tracks_gain_independently_of_phase_and_ignores_edges():
    from experiments.pamf_lora_main.w24_observation_anchor_run import center_magnitude_risk

    class Aperture:
        def aperture(self, values):
            return values

    clean = torch.ones((2, 8, 432), dtype=torch.complex64)
    shifted = 1j * clean
    shifted[..., 384:] *= 4
    assert center_magnitude_risk(Aperture(), shifted, clean) == 0
    shifted[..., :384] *= 2
    assert center_magnitude_risk(Aperture(), shifted, clean) > .1


@pytest.mark.parametrize('method', ['complex', 'debias', 'shape', 'shape-stable', 'exact-shape', 'exact-peer',
                                    'direction-calibrated', 'factorized-shape', 'private-response', 'joint-shape',
                                    'balanced-direction', 'packet-geometry', 'spectral-direction', 'band-supervision',
                                    'carrier-prior', 'fixed-carrier-prior', 'middle-phase', 'full-phase', 'outer-phase',
                                    'split-outer-phase', 'near-noise-ladder', 'peer-signal-prior'])
def test_complex_refinement_publishes_new_run_with_frozen_parents(monkeypatch, method):
    import sys
    from pathlib import PurePosixPath

    from experiments.pamf_lora_main import publish, w24_observation_anchor_run as runner

    project = PurePosixPath('/tmp/complex-refinement')
    flag = f'--wiener-{method}'
    monkeypatch.setattr(sys, 'argv', ['runner', 'publish', 'runtime.json', flag])
    monkeypatch.setattr(runner, 'read', lambda _: dict(project=str(project), python='python', frozen_sources=[]))
    monkeypatch.setattr(publish, 'release_commit', lambda _: 'existing_commit')
    runtime = {}
    monkeypatch.setattr(publish, 'release', lambda _root, _output, rt, _ssh: runtime.update(rt))
    runner.main()

    runs = project / 'runs'
    calibrated = method == 'direction-calibrated'
    factorized = method == 'factorized-shape'
    private = method == 'private-response'
    carrier_prior = method in ('carrier-prior', 'fixed-carrier-prior')
    peer_signal_prior = method == 'peer-signal-prior'
    joint = method == 'joint-shape' or carrier_prior or peer_signal_prior
    packet_geometry = method == 'packet-geometry'
    band_supervision = method == 'band-supervision'
    middle_phase = method == 'middle-phase'
    full_phase = method == 'full-phase'
    split_outer_phase = method == 'split-outer-phase'
    near_noise_ladder = method == 'near-noise-ladder'
    outer_phase = method == 'outer-phase' or split_outer_phase or near_noise_ladder
    spectral = method == 'spectral-direction' or band_supervision or middle_phase or full_phase or outer_phase
    balanced = method in ('balanced-direction', 'packet-geometry') or spectral
    exact = method.startswith('exact') or calibrated or factorized or private or joint or balanced
    constants = {'direction-calibrated': 'DIRECTION', 'factorized-shape': 'FACTORIZED', 'balanced-direction': 'BALANCED',
                 'near-noise-ladder': 'NEAR_LADDER'}
    run_constant = constants.get(method, method.replace('-', '_').upper())
    fit_root = str(runs / getattr(runner, f'WIENER_{run_constant}_RUN'))
    assert runtime['run_root'] == runtime['fit_root'] == fit_root
    key = 'wiener_exact_shape' if exact else f'wiener_{method.split("-")[0]}'
    assert runtime['train'] and runtime['phase_anchor'] and runtime[key]
    assert runtime['noise_redraw'] == (method in ('debias', 'shape', 'shape-stable', 'private-response',
                                                 'joint-shape', 'balanced-direction', 'packet-geometry',
                                                 'spectral-direction', 'band-supervision', 'carrier-prior',
                                                 'fixed-carrier-prior', 'middle-phase', 'full-phase', 'outer-phase',
                                                 'split-outer-phase', 'near-noise-ladder', 'peer-signal-prior'))
    assert runtime['shape_stable'] == (method == 'shape-stable')
    for key, name in (('wiener_phase_fit_root', runner.WIENER_PHASE_RUN), ('wiener_fit_root', runner.PEER_WIENER_RUN)):
        assert runtime[key] == str(runs / name) and runtime[key] in runtime['external_releases']
    if method != 'complex':
        assert str(runs / runner.WIENER_COMPLEX_RUN) in runtime['external_releases']
    if method.startswith('shape') or exact:
        assert runtime['wiener_debias_fit_root'] == str(runs / runner.WIENER_DEBIAS_RUN)
        assert runtime['wiener_debias_fit_root'] in runtime['external_releases']
    if exact:
        assert runtime['wiener_shape_fit_root'] == str(runs / runner.WIENER_SHAPE_RUN)
        assert runtime['exact_peer'] == (method == 'exact-peer' or calibrated or factorized)
    assert runtime['private_response'] == private
    assert runtime['joint_shape_geometry'] == joint
    assert runtime['balanced_directions'] == balanced
    assert runtime['packet_geometry'] == packet_geometry
    assert runtime['spectral_directions'] == spectral
    assert runtime['band_supervision'] == band_supervision
    assert runtime.get('middle_phase', False) == middle_phase
    assert runtime.get('full_phase', False) == full_phase
    assert runtime.get('outer_phase', False) == outer_phase
    assert runtime.get('split_outer_phase', False) == split_outer_phase
    assert runtime.get('near_noise_ladder', False) == near_noise_ladder
    assert runtime.get('peer_signal_prior', False) == peer_signal_prior
    assert runtime.get('carrier_prior', False) == carrier_prior
    assert runtime.get('fixed_carrier_prior', False) == (method == 'fixed-carrier-prior')
    if balanced:
        assert runtime['wiener_joint_shape_fit_root'] == str(runs / runner.WIENER_JOINT_SHAPE_RUN)
        assert runtime['wiener_joint_shape_fit_root'] in runtime['external_releases']
    if packet_geometry or spectral:
        assert runtime['wiener_balanced_fit_root'] == str(runs / runner.WIENER_BALANCED_RUN)
        assert runtime['wiener_balanced_fit_root'] in runtime['external_releases']
    if band_supervision or middle_phase or full_phase or outer_phase:
        assert runtime['wiener_spectral_fit_root'] == str(runs / runner.WIENER_SPECTRAL_DIRECTION_RUN)
        assert runtime['wiener_spectral_fit_root'] in runtime['external_releases']
    if middle_phase or full_phase or outer_phase:
        assert runtime['wiener_band_fit_root'] == str(runs / runner.WIENER_BAND_SUPERVISION_RUN)
        assert runtime['wiener_band_fit_root'] in runtime['external_releases']
    if outer_phase:
        assert runtime['wiener_middle_phase_fit_root'] == str(runs / runner.WIENER_MIDDLE_PHASE_RUN)
        assert runtime['wiener_middle_phase_fit_root'] in runtime['external_releases']
    if calibrated or factorized:
        assert runtime['direction_calibrated'] == calibrated
        assert runtime['factorized_shape'] == factorized
        assert runtime['wiener_exact_peer_fit_root'] == str(runs / runner.WIENER_EXACT_PEER_RUN)
        assert runtime['wiener_exact_peer_fit_root'] in runtime['external_releases']


def test_bias_intervention_preserves_primary_noise_after_removing_mean_bias():
    from experiments.pamf_lora_main.w24_observation_averaging_audit import bias_contrasts

    signal = torch.ones((2, 4), dtype=torch.complex64)
    bias = .25j
    primary = signal + bias + .5
    first_half = torch.stack((signal + bias + 1, signal + bias - 1))
    second_half = torch.stack((signal + bias + 2, signal + bias - 2))
    mean, debiased, power = bias_contrasts(primary, signal, torch.cat((first_half, second_half)))
    torch.testing.assert_close(mean, signal + bias)
    torch.testing.assert_close(debiased, signal + .5)
    torch.testing.assert_close(power[0], torch.tensor([.0625, 10 / 3, .3125]))


def test_bias_teacher_averages_independent_antithetic_outputs_in_physical_units(monkeypatch):
    import numpy as np
    from experiments.pamf_lora_main import w24_observation_debias_fit as fit

    def context(dura, raw):
        scale = raw.abs().mean(-1, keepdim=True)
        return scale, raw / scale, raw / scale

    class QuarterRemoval:
        def parent_terms(self, observed, _predicted):
            return .25 * observed, observed.real[:, 0] * 0

        def parent(self, observed, expected):
            return self.parent_terms(observed, expected)[0]

    monkeypatch.setattr(fit, 'observation_context', context)
    monkeypatch.setattr(fit, 'offband_power', lambda x: torch.ones(len(x)))
    reference = np.full((1, 4), 2 + 1j, dtype=np.complex64)
    positives = [reference + np.complex64(1 + 2j), reference + np.complex64(-.25j)]
    redraws = tuple(torch.from_numpy(x) for x in fit.antithetic_views(reference, positives))
    truth = torch.from_numpy(reference)
    for raw in (truth + .75j, truth - 2j):
        _, bias, _ = fit.terms(QuarterRemoval(), None, .1, raw, truth, *redraws)
        scale, *_ = context(None, raw)
        torch.testing.assert_close(bias * scale, -.25 * truth, atol=2e-7, rtol=1e-6)


def test_bias_distillation_uses_source_packets_disjoint_from_parent_and_holdout():
    import numpy as np
    from experiments.pamf_lora_main import w24_observation_debias_fit as fit

    rx = np.repeat(fit.SOURCE, 2600)
    parent = fit.training_panel(rx, expanded=True)
    old_cal = fit.calibration_rows(rx, parent)
    training, heldout, calibration = fit.independent_panels(rx)
    assert training.shape == parent.shape and calibration == len(old_cal) == 600
    assert len(heldout) == 100
    shape_fit, shape_holdout, shape_cal = fit.independent_panels(rx, shape=True)
    assert shape_fit.shape == training.shape and shape_cal == calibration
    partitions = np.concatenate((training.ravel(), heldout, parent.ravel(), old_cal, shape_fit.ravel(), shape_holdout))
    assert np.unique(partitions).size == len(partitions)


def test_bias_geometry_separates_packet_and_chirp_gain_from_local_shape():
    from experiments.pamf_lora_main.w24_observation_averaging_audit import bias_geometry

    signal = torch.ones((1, 8192), dtype=torch.complex64)
    common = signal * .125j
    relative = signal * torch.tensor([-.25, .25]).repeat_interleave(4096)
    shape = signal * torch.tensor([-.5, .5]).repeat(4096)
    pieces = bias_geometry(common + relative + shape, signal)
    for actual, expected in zip(pieces, (common, relative, shape, common + relative), strict=True):
        torch.testing.assert_close(actual, expected)
    for left, right in ((0, 1), (0, 2), (1, 2)):
        assert (pieces[left] * pieces[right].conj()).sum() == 0


def test_shape_refinement_keeps_parent_chirp_gain_after_nonzero_edit():
    from experiments.pamf_lora_main.w24_observation_residual import WienerShapeRefinement

    class Parent(torch.nn.Module):
        def residual_and_baseline(self, observed, expected):
            return .25 * observed, expected, observed.real.new_zeros(observed.shape[0])

    head = WienerShapeRefinement(Parent())
    torch.manual_seed(43)
    observed = torch.randn(2, 8192, dtype=torch.complex64)
    baseline = .75 * observed
    with torch.no_grad():
        head.refinement[-1].bias.copy_(torch.tensor([.25, .1, -.4]))
    corrected = observed - head(observed, observed)
    change = (corrected - baseline).unflatten(-1, (8, 1024))
    inner = (change * baseline.unflatten(-1, (8, 1024)).conj()).sum(-1)
    torch.testing.assert_close(inner, torch.zeros_like(inner), atol=2e-5, rtol=0)
    assert change.abs().sum() > 0


def test_shape_risk_separates_average_bias_from_signed_noise_response():
    from experiments.pamf_lora_main.w24_observation_debias_fit import shape_risk

    class Aperture:
        def aperture(self, values):
            return values.unflatten(-1, (8, 432))

    angle = torch.arange(8 * 432) / 5.
    bias, response = (x[None] for x in (.1 * torch.exp(1j * angle), .3 * torch.exp(-1j * angle)))
    ratio = torch.full((1, 1), .25)
    good = shape_risk(Aperture(), bias + response, (bias - response) / ratio, ratio, bias, response)
    flipped = shape_risk(Aperture(), bias - response, (bias + response) / ratio, ratio, bias, response)
    stable = shape_risk(Aperture(), bias, bias / ratio, ratio, bias, response, stable=True)
    unstable = shape_risk(Aperture(), bias + response, (bias - response) / ratio,
                          ratio, bias, response, stable=True)
    torch.testing.assert_close(good, torch.zeros_like(good), atol=1e-12, rtol=0)
    torch.testing.assert_close(stable, torch.zeros_like(stable), atol=1e-12, rtol=0)
    assert flipped > 1.
    assert unstable > 1.


def test_shape_anchor_oracles_make_feasible_edits_against_parent_gain():
    from experiments.pamf_lora_main.w24_observation_averaging_audit import anchored_shape_oracles

    clean = torch.ones((1, 8192), dtype=torch.complex64)
    local = .25 * torch.tensor([1j, -1j]).repeat(4096)
    learned = .8 * clean + local
    bias = .3j * clean + .4 * local
    outputs, edits = anchored_shape_oracles(learned, clean, bias)
    torch.testing.assert_close(outputs[0], learned - .4 * local)
    for value in outputs[1:]:
        inner = (learned.conj() * (value - learned)).unflatten(-1, (8, 1024)).sum(-1)
        torch.testing.assert_close(inner, torch.zeros_like(inner), atol=2e-5, rtol=0)
    oracle_error = (outputs[2] - clean) / learned
    torch.testing.assert_close(oracle_error, oracle_error[:, :1].expand_as(oracle_error))
    assert edits[1].abs().square().sum() < edits[0].abs().square().sum()
    assert edits[2].abs().square().sum() < (learned - clean).abs().square().sum()


def test_exact_shape_teacher_uses_each_observations_parent_gain(monkeypatch):
    from experiments.pamf_lora_main import w24_observation_exact_fit as fit

    def context(dura, raw):
        scale = raw.abs().square().mean(-1, keepdim=True).sqrt()
        return scale, raw / scale, raw / scale

    class PassThrough:
        def parent_terms(self, observed, _predicted):
            return torch.zeros_like(observed), observed.real[:, 0] * 0

    monkeypatch.setattr(fit, 'observation_context', context)
    exact = torch.ones((1, 8192), dtype=torch.complex64)
    phase = torch.tensor([-.25j, .25j], dtype=torch.complex64).repeat(4096)
    views = (exact + phase, exact - phase)
    for raw in views:
        inputs, target, error = fit.exact_terms(PassThrough(), None, raw, exact)
        q = inputs[0].unflatten(-1, (8, 1024))
        delta = target.unflatten(-1, (8, 1024))
        inner = (q.conj() * delta).sum(-1)
        torch.testing.assert_close(inner, torch.zeros_like(inner), atol=2e-5, rtol=0)
        after = error - target
        torch.testing.assert_close(after / inputs[0], (after / inputs[0])[:, :1].expand_as(after))
        assert target.abs().sum() > 0


def test_peer_shape_head_uses_same_gain_constraint_at_nonzero_weights():
    from experiments.pamf_lora_main.w24_observation_residual import WienerPeerShapeRefinement, WienerShapeRefinement

    class Parent(torch.nn.Module):
        def residual_and_baseline(self, observed, expected):
            return .25 * observed, expected, observed.real.new_zeros(observed.shape[0])

    torch.manual_seed(41)
    local = WienerShapeRefinement(Parent())
    torch.manual_seed(41)
    head = WienerPeerShapeRefinement(Parent())
    torch.testing.assert_close(head.refinement[0].weight[:, :13], local.refinement[0].weight)
    assert torch.count_nonzero(head.refinement[0].weight[:, 13:]) == 0
    torch.manual_seed(196)
    observed = torch.randn(1, 8192, dtype=torch.complex64)
    with torch.no_grad():
        torch.testing.assert_close(head(observed, observed), .25 * observed, rtol=0, atol=0)
        head.refinement[-1].weight.normal_(std=.05)
        correction = (.25 * observed - head(observed, observed)).unflatten(-1, (8, 1024))
    phi = (correction * observed.unflatten(-1, (8, 1024)).conj()).sum(-1)
    torch.testing.assert_close(phi, torch.zeros_like(phi), atol=2e-5, rtol=0)
    assert correction.abs().sum() > 0


def test_exact_shape_source_panel_excludes_prior_fit_calibration_and_holdout():
    import numpy as np
    from experiments.pamf_lora_main import w24_observation_exact_fit as fit

    rx = np.repeat(fit.SOURCE, 5040)
    table, heldout, size = fit.exact_panels(rx)
    first = fit.training_panel(rx, expanded=True)
    ca = fit.calibration_rows(rx, first)
    p2, h2, _ = fit.independent_panels(rx)
    p3, h3, _ = fit.independent_panels(rx, shape=True)
    assert len(heldout) == 100 and size == 600 and table.shape == first.shape
    direction, direction_holdout, _ = fit.exact_panels(rx, calibrated=True)
    assert direction.shape == table.shape and direction_holdout.shape == heldout.shape
    factorized, factorized_holdout, _ = fit.exact_panels(rx, factorized=True)
    assert factorized.shape == table.shape and factorized_holdout.shape == heldout.shape
    private, private_holdout, _ = fit.exact_panels(rx, private=True)
    assert private.shape == table.shape and private_holdout.shape == heldout.shape
    combined = np.concatenate((first.ravel(), ca, p2.ravel(), h2, p3.ravel(), h3, table.ravel(), heldout,
                               direction.ravel(), direction_holdout, factorized.ravel(), factorized_holdout,
                               private.ravel(), private_holdout))
    assert np.unique(combined).size == len(combined)

    expanded, expanded_holdout, calibration = fit.exact_panels(rx, private=True, expand_private=True)
    assert expanded.shape == (len(fit.VIEWS), 960) and calibration == size
    assert np.array_equal(expanded_holdout, private_holdout)
    assert set(private.ravel()) <= set(expanded.ravel())
    excluded = np.concatenate((first.ravel(), ca, p2.ravel(), h2, p3.ravel(), h3, heldout,
                               direction_holdout, factorized_holdout, private_holdout))
    assert np.unique(expanded).size == expanded.size
    assert not np.intersect1d(expanded, excluded).size


def test_calibration_starts_at_r35_and_retains_complex_gain_after_scaling():
    from experiments.pamf_lora_main.w24_observation_residual import (
        WienerDirectionCalibratedRefinement, WienerPeerShapeRefinement,
    )

    class Parent(torch.nn.Module):
        def residual_and_baseline(self, observed, expected):
            return .25 * observed, expected, observed.real.new_zeros(observed.shape[0])

    backbone = WienerPeerShapeRefinement(Parent())
    with torch.no_grad():
        backbone.refinement[-1].bias.copy_(torch.tensor([.25, .1, -.4]))
    head = WienerDirectionCalibratedRefinement(backbone)
    observed = torch.randn(1, 8192, dtype=torch.complex64)
    removed = .25 * observed
    inputs = observed, observed, removed, torch.zeros(1)
    torch.testing.assert_close(head.removed_delta(*inputs), backbone.removed_delta(*inputs), atol=0, rtol=0)
    with torch.no_grad():
        head.refinement['gain'][-1].bias.fill_(-.5)
    delta, gain = head.direction_and_gain(*inputs)
    assert (gain > 0).all() and (gain < 1).all()
    gain.sum().backward()
    assert all(p.grad is None for p in head.refinement['direction'].parameters())
    scaled = head.removed_delta(*inputs).unflatten(-1, (8, 1024))
    assert scaled.abs().sum() < delta.abs().sum()
    inner = (scaled * (observed - removed).unflatten(-1, (8, 1024)).conj()).sum(-1)
    torch.testing.assert_close(inner, torch.zeros_like(inner), atol=2e-5, rtol=0)


def test_signed_shape_and_gain_losses_distinguish_reversed_edits():
    from experiments.pamf_lora_main.w24_observation_exact_fit import gain_risk, signed_direction_risk

    target = torch.tensor([1 + .5j, 0 - 1j], dtype=torch.complex64).expand(1, 8, -1)
    torch.testing.assert_close(signed_direction_risk(.5 * target, target), torch.tensor(0.), atol=1e-6, rtol=0)
    torch.testing.assert_close(signed_direction_risk(1j * target, target), torch.tensor(1.))
    torch.testing.assert_close(signed_direction_risk(-target, target), torch.tensor(2.))
    assert signed_direction_risk(target, torch.zeros_like(target)) == 0
    gain = torch.full((1, 8, 1), .5)
    torch.testing.assert_close(gain_risk(2 * target, target, gain), torch.tensor(0.))
    torch.testing.assert_close(gain_risk(-target, target, torch.zeros_like(gain)), torch.tensor(0.))
    assert gain_risk(-target, target, gain) > 0


def test_coherent_shape_keeps_the_repeatable_edit_and_eliminates_chirp_gain():
    from experiments.pamf_lora_main.w24_observation_residual import chirp_common_axis, coherent_chirp_edit

    carrier = torch.exp(1j * torch.arange(8) / 2)[None, :, None]
    waveform = torch.ones((1, 1, 1024), dtype=torch.complex64)
    base = (carrier * waveform).flatten(-2)
    shape = torch.tensor([-1j, 1j], dtype=torch.complex64).repeat(512)[None, None]
    common = carrier * shape
    private = common * torch.tensor([1, -1] * 4)[None, :, None]
    mixed = (common + private + .25j * carrier * waveform).flatten(-2)
    actual = coherent_chirp_edit(mixed, base, chirp_common_axis(base)).unflatten(-1, (8, 1024))
    torch.testing.assert_close(actual, common)
    gain = (actual * (carrier * waveform).conj()).mean(-1)
    torch.testing.assert_close(gain, torch.zeros_like(gain), atol=2e-7, rtol=0)


def test_factorized_shape_inherits_r35_and_trains_both_branches():
    from experiments.pamf_lora_main.w24_observation_exact_fit import factorized_risk
    from experiments.pamf_lora_main.w24_observation_residual import (
        WienerFactorizedShapeRefinement, WienerPeerShapeRefinement, chirp_shape,
    )

    class Parent(torch.nn.Module):
        pass

    class Aperture:
        def aperture(self, values):
            return values.unflatten(-1, (8, 1024))[..., :432]

    backbone = WienerPeerShapeRefinement(Parent())
    with torch.no_grad():
        backbone.refinement[-1].bias.copy_(torch.tensor([.25, .1, -.4]))
    head = WienerFactorizedShapeRefinement(backbone)
    torch.manual_seed(20261208)
    observed = torch.randn(1, 8192, dtype=torch.complex64)
    inputs = observed, observed, .25 * observed, torch.zeros(1)
    torch.testing.assert_close(head.removed_delta(*inputs), backbone.removed_delta(*inputs), atol=0, rtol=0)
    target = chirp_shape(.1 * torch.randn_like(observed), .75 * observed)
    loss = factorized_risk(Aperture(), *head.proposals(*inputs), target)
    loss.backward()
    for branch in head.refinement.values():
        grad = branch[-1].bias.grad
        assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0


def test_direction_audit_separates_signed_oracle_progress_from_wrong_shape():
    from experiments.pamf_lora_main.w24_observation_direction_audit import split_direction

    exact = torch.tensor([1 + .5j, -1 - .5j], dtype=torch.complex64).repeat(4096)[None, :]
    gain = torch.tensor([.25, -.5], dtype=torch.float32).repeat_interleave(4096)
    transverse = .2j * exact
    aligned, spill = split_direction(exact * gain + transverse, exact)
    torch.testing.assert_close(aligned, exact * gain)
    torch.testing.assert_close(spill, transverse)


def test_attribution_replaces_direction_at_the_same_branch_norm():
    from experiments.pamf_lora_main.w24_observation_direction_audit import match_edit_norm

    oracle = torch.tensor([[1j, 0], [0, 0], [0, 1]], dtype=torch.complex64)
    learned = torch.tensor([[0, 3], [4, 0], [0, 0]], dtype=torch.complex64)
    matched = match_edit_norm(oracle, learned)
    torch.testing.assert_close(matched, torch.tensor([[3j, 0], [4, 0], [0, 0]], dtype=torch.complex64))
    torch.testing.assert_close(matched.abs().square().sum(-1), learned.abs().square().sum(-1))


def test_private_response_projector_excludes_common_and_chirp_gains_with_rank_deficiency():
    from experiments.pamf_lora_main.w24_observation_residual import private_chirp_edit, private_chirp_geometry

    torch.manual_seed(19)
    phase = torch.exp(1j * torch.arange(8) / 2)[None, :, None]
    common = torch.randn(1, 1, 1024, dtype=torch.complex64)
    baseline = torch.cat((phase * common, phase * common + .3 * torch.randn(1, 8, 1024, dtype=torch.complex64)))
    geometry = private_chirp_geometry(baseline.flatten(-2))
    edits = torch.randn_like(baseline).flatten(-2)
    private = private_chirp_edit(edits, *geometry)
    torch.testing.assert_close(private_chirp_edit(private, *geometry), private, rtol=1e-5, atol=3e-6)
    unit, axis, _ = geometry
    chirps = private.reshape_as(baseline)
    coherent = (axis.conj() * chirps).sum(-2)
    gains = (unit.conj() * chirps).sum(-1)
    torch.testing.assert_close(coherent, torch.zeros_like(coherent), rtol=0, atol=4e-6)
    torch.testing.assert_close(gains, torch.zeros_like(gains), rtol=0, atol=4e-6)
    assert torch.linalg.vector_norm(private) > .5 * torch.linalg.vector_norm(edits)


def test_private_pair_loss_uses_the_same_physical_scale_and_correct_direction():
    from experiments.pamf_lora_main.w24_observation_private_fit import private_response_risk

    class Aperture:
        def aperture(self, values):
            return values.unflatten(-1, (8, 1024))[..., :432]

    first = .1 * torch.randn(1, 8192, dtype=torch.complex64)
    second = .1 * torch.randn_like(first)
    ratio = torch.tensor([[.65]])
    good = private_response_risk(Aperture(), first, second, first, second, ratio)
    static = .5 * (first + second * ratio)
    bad = private_response_risk(Aperture(), static, static / ratio, first, second, ratio)
    torch.testing.assert_close(good, torch.tensor(0.), atol=1e-6, rtol=0)
    assert bad > .2


def test_private_ceiling_replacement_uses_only_the_candidate_edit_space(monkeypatch):
    from experiments.pamf_lora_main import w24_observation_direction_audit as audit

    class ZeroEdit:
        def parent_terms(self, observed, predicted):
            return torch.zeros_like(observed), observed.real[:, 0] * 0

        def removed_delta(self, observed, predicted, removed, variance, *, geometry):
            return torch.zeros_like(observed)

    torch.manual_seed(42)
    raw = torch.randn(1, 8192, dtype=torch.complex64)
    exact = raw + .1 * torch.randn_like(raw)
    monkeypatch.setattr(audit, 'observation_context', lambda _, x: (torch.ones(1, 1), x, x))
    monkeypatch.setattr(audit, 'offband_power', lambda x: torch.ones(x.shape[0]))
    outputs, energies = audit.private_readouts(ZeroEdit(), None, .5, raw, exact)
    modes = dict(zip(audit.PRIVATE_MODES, outputs, strict=True))
    torch.testing.assert_close(modes['matched_exact_private'], raw, atol=0, rtol=0)
    torch.testing.assert_close(modes['exact_private'] + modes['exact_excluded_shape'] - raw, modes['exact_shape'])
    torch.testing.assert_close(energies[:, 2] + energies[:, 3], energies[:, 4], atol=1e-7, rtol=0)


def test_joint_w24_geometry_preserves_gain_and_exposes_local_phase_changes():
    from experiments.pamf_lora_main.w24_observation_private_fit import aperture_geometry

    torch.manual_seed(17)
    center = torch.randn(1, 8, 384, dtype=torch.complex64)
    gain = torch.exp(1j * torch.arange(8)) * torch.linspace(.5, 1.5, 8)
    changed = center.clone()
    changed[..., 30:160] *= 1j
    original, scaled, perturbed = (aperture_geometry(x) for x in (center, center * gain[None, :, None], changed))
    for fit, reference in zip(scaled, original, strict=True):
        torch.testing.assert_close(fit, reference, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(perturbed[0], original[0])
    assert (perturbed[-1] - original[-1]).abs().square().mean() > .05


def test_joint_shape_trains_both_outputs_toward_the_same_reconstruction():
    from experiments.pamf_lora_main.w24_observation_private_fit import coupled_response_risk
    from experiments.pamf_lora_main.w24_observation_residual import WienerJointShapeRefinement, chirp_shape

    class Aperture:
        def aperture(self, values):
            return values.unflatten(-1, (8, 1024))[..., :432]

    torch.manual_seed(43)
    head = WienerJointShapeRefinement(torch.nn.Identity())
    reference = torch.randn(1, 8192, dtype=torch.complex64)
    pairs = []
    for ratio in (1., .8):
        observed = reference + .12 * torch.randn_like(reference)
        removed = .02 * observed
        base = observed - removed
        estimate = head.removed_delta(observed, reference, removed, torch.zeros(1))
        assert estimate.count_nonzero() == 0
        pairs.append((estimate, chirp_shape(base - reference, base), torch.tensor([[ratio]]), base))
    loss = coupled_response_risk(Aperture(), *pairs)
    loss.backward()
    for branch in head.refinement[-1].bias.grad.chunk(2):
        assert torch.isfinite(branch).all() and branch.abs().sum() > 0
    torch.testing.assert_close(coupled_response_risk(Aperture(), *((p[1], *p[1:]) for p in pairs)),
                               torch.zeros(()), atol=2e-6, rtol=0)


def test_joint_dose_interventions_preserve_total_edit_and_isolate_branch_allocation():
    from experiments.pamf_lora_main.w24_observation_direction_audit import joint_dose_edits
    from experiments.pamf_lora_main.w24_observation_residual import (
        chirp_shape, private_chirp_edit, private_chirp_geometry,
    )

    torch.manual_seed(18)
    base = torch.randn(2, 8192, dtype=torch.complex64)
    geometry = private_chirp_geometry(base)
    learned = chirp_shape(torch.randn_like(base), base)
    exact = .5 * chirp_shape(torch.randn_like(base), base)
    direction, allocation, both, original_private, exact_private = joint_dose_edits(learned, exact, geometry)
    norm = lambda x: torch.linalg.vector_norm(x, dim=-1)
    for x in (direction, allocation, both):
        torch.testing.assert_close(norm(x), norm(learned))
    fraction = lambda x: norm(private_chirp_edit(x, *geometry)) / norm(x)
    torch.testing.assert_close(fraction(direction), norm(original_private) / norm(learned), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(fraction(allocation), norm(exact_private) / norm(exact), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(both / norm(both)[:, None], exact / norm(exact)[:, None])


def test_balanced_direction_respects_energy_fraction_and_trains_after_zero_dose():
    from experiments.pamf_lora_main.w24_observation_private_fit import balanced_view_risk
    from experiments.pamf_lora_main.w24_observation_residual import (
        WienerBalancedDirectionRefinement, WienerJointShapeRefinement, chirp_shape, private_chirp_edit,
        private_chirp_geometry,
    )

    class Aperture:
        def aperture(self, values):
            return values.unflatten(-1, (8, 1024))[..., :432]

    torch.manual_seed(23)
    backbone = WienerJointShapeRefinement(torch.nn.Identity())
    with torch.no_grad():
        backbone.refinement[-1].bias.copy_(torch.tensor([.3, .2, .1, -.3, .4, .2]))
    head = WienerBalancedDirectionRefinement(backbone)
    raw = torch.randn(2, 8192, dtype=torch.complex64)
    removed = .2 * raw
    parent = raw - removed
    geometry = private_chirp_geometry(parent)
    inputs = raw, raw, removed, torch.zeros(2)
    target = chirp_shape(.1 * torch.randn_like(raw), parent)
    details = head.directions_and_dose(*inputs, geometry=geometry)
    torch.testing.assert_close(head.removed_delta(*inputs), torch.zeros_like(raw), atol=0, rtol=0)
    loss, _ = balanced_view_risk(Aperture(), details, target, geometry)
    loss.backward()
    for branch in head.refinement['shape'][-1].bias.grad.chunk(2):
        assert torch.isfinite(branch).all() and branch.abs().sum() > 0
    assert head.refinement['calibration'][-1].bias.grad.abs().sum() > 0
    with torch.no_grad():
        head.refinement['calibration'][-1].bias.copy_(torch.tensor([1., -.8]))
        edit = head.removed_delta(*inputs, geometry=geometry)
        _, _, fraction, _, level = head.directions_and_dose(*inputs, geometry=geometry)
        power = edit.abs().square().mean(-1, keepdim=True)
        private_power = private_chirp_edit(edit, *geometry).abs().square().mean(-1, keepdim=True)
        torch.testing.assert_close(private_power / power, fraction, rtol=1e-5, atol=3e-6)
        torch.testing.assert_close(power.sqrt(), level)


def test_balanced_dose_audit_can_compare_a_direction_with_zero_learned_dose(monkeypatch):
    from experiments.pamf_lora_main import w24_observation_direction_audit as audit

    class Balanced:
        def parent_terms(self, observed, predicted):
            return torch.zeros_like(observed), torch.zeros(1)

        def directions_and_dose(self, observed, predicted, removed, variance, *, geometry):
            return 1j * observed, 1j * observed, torch.full((1, 1), .5), torch.zeros(1, 1), torch.ones(1, 1)

    class Earlier:
        def removed_delta(self, observed, predicted, removed, variance, *, geometry):
            return .2 * observed

    raw = torch.ones(1, 8192, dtype=torch.complex64)
    exact = raw + .1 * torch.tensor([1j, -1j]).repeat(4096)[None]
    monkeypatch.setattr(audit, 'observation_context', lambda _, x: (torch.ones(1, 1), x, x))
    monkeypatch.setattr(audit, 'offband_power', lambda x: torch.ones(x.shape[0]))
    outputs, energies = audit.balanced_readouts(Balanced(), Earlier(), None, .5, raw, exact)
    modes = dict(zip(audit.BALANCED_MODES, outputs, strict=True))
    torch.testing.assert_close(modes['learned'], raw, atol=0, rtol=0)
    torch.testing.assert_close(modes['exact_at_learned_dose'], raw, atol=0, rtol=0)
    torch.testing.assert_close(modes['learned_at_r42_dose'], raw - .2j * raw)
    torch.testing.assert_close(energies[:, 1], energies[:, 2])
    torch.testing.assert_close(energies[:, 1], energies[:, 4])


def test_packet_geometry_ignores_constant_and_affine_carrier_but_retains_local_change():
    from experiments.pamf_lora_main.w24_observation_private_fit import packet_relation_risk, packet_signature

    class Aperture:
        def aperture(self, values):
            return values.unflatten(-1, (8, 432))

    torch.manual_seed(19)
    waveform = torch.randn(3, 8, 432, dtype=torch.complex64)
    carrier = torch.exp(1j * torch.linspace(0, 6., 432))[None, None]
    perturbed = waveform.clone()
    perturbed[..., 20:100:2] *= .7j
    clean, aligned, changed = (packet_signature(Aperture(), x.flatten(-2))
                               for x in (waveform, waveform * carrier * 1.7j, perturbed))
    torch.testing.assert_close(clean, aligned, atol=1e-6, rtol=1e-6)
    assert clean.shape == (3, 288)
    assert packet_relation_risk(clean, clean, clean, clean) == 0
    assert packet_relation_risk(clean, changed, clean, clean) > 0
    assert packet_relation_risk(clean, clean.roll(1, 0), clean, clean) > 0


def test_packet_geometry_warm_start_preserves_ratio_but_resets_actual_dose():
    from experiments.pamf_lora_main.w24_observation_residual import (
        WienerBalancedDirectionRefinement, WienerJointShapeRefinement,
    )

    earlier = WienerBalancedDirectionRefinement(WienerJointShapeRefinement(torch.nn.Identity()))
    with torch.no_grad():
        earlier.refinement['calibration'][-1].weight.fill_(.1)
        earlier.refinement['calibration'][-1].bias.copy_(torch.tensor([.4, -.8]))
    model = WienerBalancedDirectionRefinement(earlier)
    last = model.refinement['calibration'][-1]
    assert last.weight[0].count_nonzero() == 0 and last.bias[0] == 0
    torch.testing.assert_close(last.weight[1], earlier.refinement['calibration'][-1].weight[1])
    torch.testing.assert_close(last.bias[1], earlier.refinement['calibration'][-1].bias[1])


def test_signature_gradient_span_splits_exact_shape_without_chirp_gain_changes():
    from experiments.pamf_lora_main.w24_observation_direction_audit import signature_span
    from experiments.pamf_lora_main.w24_observation_residual import chirp_shape

    class Aperture:
        def aperture(self, values):
            return values.unflatten(-1, (8, 1024))[..., :432]

    torch.manual_seed(13)
    base = torch.randn(2, 8192, dtype=torch.complex64)
    shape = chirp_shape(.1 * torch.randn_like(base), base)
    amplitude, curvature = signature_span(Aperture(), base, shape)
    remaining = shape - amplitude - curvature
    for edit in (amplitude, curvature, remaining):
        gain = (edit * base.conj()).unflatten(-1, (8, 1024)).mean(-1)
        torch.testing.assert_close(gain, torch.zeros_like(gain), rtol=0, atol=1e-6)
    assert (amplitude + curvature).abs().square().mean() > 0
    partitioned_power = sum(x.abs().square().mean() for x in (amplitude, curvature, remaining))
    torch.testing.assert_close(partitioned_power, shape.abs().square().mean(), rtol=1e-5, atol=1e-7)


def test_spectral_edits_start_from_the_same_directions_and_follow_complex_rotation():
    from experiments.pamf_lora_main.w24_observation_residual import (
        WienerBalancedDirectionRefinement, WienerJointShapeRefinement, WienerSpectralDirectionRefinement,
        private_chirp_geometry,
    )

    torch.manual_seed(74)
    parent = WienerBalancedDirectionRefinement(WienerJointShapeRefinement(torch.nn.Identity()))
    with torch.no_grad():
        parent.refinement['shape'][-1].bias.fill_(.1)
    child = WienerSpectralDirectionRefinement(parent)
    rx = torch.randn(2, 8192, dtype=torch.complex64)
    baseline = .85 * rx
    removed = rx - baseline
    reference = .7 * rx
    logvar = rx.real[:, 0].new_full((len(rx),), -2.)
    raw = rx, reference, removed, logvar, private_chirp_geometry(baseline)
    inherited = parent.raw_shape_edits(*raw)
    actual = child.raw_shape_edits(*raw)
    for old, new in zip(inherited, actual, strict=True):
        torch.testing.assert_close(new, old, rtol=0, atol=0)
    torch.testing.assert_close(child.removed_delta(*raw[:-1]), torch.zeros_like(rx), rtol=0, atol=0)

    desired = .1 * torch.randn_like(rx)
    loss = sum((x - desired).abs().square().mean() for x in actual)
    loss.backward()
    gradient = child.refinement['spectral'][-1].weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0

    with torch.no_grad():
        child.refinement['spectral'][-1].bias.copy_(torch.tensor([.2, -.1, -.2, .4]))
        spin = torch.tensor(1j)
        rotated = rx * spin, reference * spin, removed * spin, logvar, private_chirp_geometry(baseline * spin)
        for x, turned in zip(child.raw_shape_edits(*raw), child.raw_shape_edits(*rotated), strict=True):
            torch.testing.assert_close(turned, x * spin, atol=1e-5, rtol=1e-5)


def test_dechirped_oracle_bands_follow_the_observed_carrier_across_fft_wrap():
    from experiments.pamf_lora_main.w24_observation_direction_audit import dechirped_shape_bands
    from experiments.pamf_lora_main.w24_observation_residual import nominal_chirp

    chirp = nominal_chirp()
    time = torch.arange(1024, dtype=torch.float64) / 1024
    carrier = torch.exp(-3j * 2 * torch.pi * time).to(chirp.dtype)
    reference = (carrier * chirp).repeat(8)[None]
    components = [gain * reference * torch.exp(1j * 2 * torch.pi * bandwidth * time).repeat(8)[None].to(chirp.dtype)
                  for gain, bandwidth in ((.1, 4), (.2, 19), (.3, -42))]
    shape = sum(components)
    edits, power = dechirped_shape_bands(shape, reference, chirp)
    for recovered, wanted in zip(edits, components, strict=True):
        torch.testing.assert_close(recovered, wanted, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(sum(edits), shape, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(power, torch.tensor([[.01, .04, .09, .14]]))


def test_band_supervision_prioritizes_the_middle_direction_at_matched_power():
    from experiments.pamf_lora_main.w24_observation_private_fit import band_agreement, band_direction_risk
    from experiments.pamf_lora_main.w24_observation_residual import nominal_chirp

    chirp = nominal_chirp()
    time = torch.arange(1024, dtype=torch.float64) / 1024
    ref = chirp.repeat(8)[None]
    parts = [.2 * ref * torch.exp(2j * torch.pi * frequency * time).repeat(8)[None].to(chirp.dtype)
             for frequency in (4, 21, -46)]
    wanted = sum(parts)
    near_flip = wanted - 2 * parts[0]
    mid_flip = wanted - 2 * parts[1]
    cosine, estimate, target = band_agreement(mid_flip, wanted, ref, chirp)
    torch.testing.assert_close(cosine, torch.tensor([[1., -1., 1.]]))
    torch.testing.assert_close(estimate, target)

    def risk(x):
        return band_direction_risk(chirp, (x, x, torch.full((1, 1), .5), None, None), wanted, ref)

    torch.testing.assert_close(risk(wanted), torch.zeros(()), atol=1e-6, rtol=0)
    torch.testing.assert_close(risk(mid_flip), 2 * risk(near_flip))


def test_spectral_band_warm_start_keeps_the_existing_frequency_weights():
    from experiments.pamf_lora_main.w24_observation_residual import (
        WienerBalancedDirectionRefinement, WienerJointShapeRefinement, WienerSpectralDirectionRefinement,
    )

    earlier = WienerSpectralDirectionRefinement(WienerBalancedDirectionRefinement(
        WienerJointShapeRefinement(torch.nn.Identity()),
    ))
    with torch.no_grad():
        earlier.refinement['spectral'][-1].weight.fill_(.15)
        earlier.refinement['calibration'][-1].bias.copy_(torch.tensor([.3, -.7]))
    warm = WienerSpectralDirectionRefinement(earlier)
    torch.testing.assert_close(warm.refinement['spectral'][-1].weight, earlier.refinement['spectral'][-1].weight)
    torch.testing.assert_close(warm.refinement['calibration'][-1].bias, torch.tensor([0., -.7]))


def test_middle_band_swap_retains_recipient_norm_and_other_bands():
    from experiments.pamf_lora_main.w24_observation_direction_audit import middle_band_swaps
    from experiments.pamf_lora_main.w24_observation_residual import nominal_chirp

    chirp = nominal_chirp()
    time = torch.arange(1024, dtype=torch.float64) / 1024
    baseline = chirp.repeat(8)[None]
    near, middle, far = (baseline * torch.exp(2j * torch.pi * frequency * time).repeat(8)[None].to(chirp.dtype)
                         for frequency in (3, 18, 40))
    learned = .1 * near + .2 * middle + .3 * far
    earlier = .4 * near - .5j * middle + .6 * far
    oracle = .1 * near - .7 * middle + .3 * far
    (new_from_old, old_from_new, matched, full), metrics = middle_band_swaps(learned, earlier, oracle, baseline, chirp)
    torch.testing.assert_close(new_from_old, .1 * near - .2j * middle + .3 * far)
    torch.testing.assert_close(old_from_new, .4 * near + .5 * middle + .6 * far)
    torch.testing.assert_close(matched, .1 * near - .2 * middle + .3 * far)
    torch.testing.assert_close(full, oracle)
    torch.testing.assert_close(metrics[:, 0], metrics[:, 3])
    torch.testing.assert_close(metrics[:, 1], metrics[:, 4])
    torch.testing.assert_close(metrics[:, 0], metrics[:, 5])


def test_carrier_prior_excludes_the_coefficient_that_it_predicts():
    from experiments.pamf_lora_main.w24_observation_residual import CarrierSpectralPrior

    prior = CarrierSpectralPrior()
    observed = torch.randn(1, 8, 64, dtype=torch.complex64)
    updated = observed.clone()
    updated[:, 3, 12] += 1 + 2j
    before, after = prior(observed), prior(updated)
    for first, second in zip(before, after, strict=True):
        torch.testing.assert_close(first[:, 3, 12], second[:, 3, 12])
    assert before[1].gt(0).all()


def test_carrier_prior_zero_blend_matches_parent_and_preserves_complex_gain():
    from experiments.pamf_lora_main.w24_observation_residual import WienerCarrierPriorRefinement, nominal_chirp

    class Parent(torch.nn.Module):
        def residual_and_baseline(self, observed, predicted):
            removed = .25 * (observed - predicted)
            return removed, observed - removed, observed.real.new_full((len(observed),), -5.)

    head = WienerCarrierPriorRefinement(Parent())
    clean = nominal_chirp().repeat(8)[None]
    observed = clean + .12 * torch.randn_like(clean)
    removed, base, variance = head.parent.residual_and_baseline(observed, clean)
    assert torch.equal(head(observed, clean), removed)
    with torch.no_grad():
        head.refinement.blend.fill_(.6)
    edit = head.removed_delta(observed, clean, removed, variance)
    assert edit.abs().mean() > 0
    leakage = (base.conj() * edit).unflatten(-1, (8, 1024)).mean(-1)
    torch.testing.assert_close(leakage, torch.zeros_like(leakage), atol=1e-6, rtol=0.)


def test_projected_carrier_blend_recovers_after_update_outside_its_bounds():
    from experiments.pamf_lora_main.w24_observation_residual import CarrierSpectralPrior

    prior = CarrierSpectralPrior()
    optimizer = torch.optim.SGD([prior.blend], lr=.5)
    prior.blend.clamp(0, 1).backward()
    optimizer.step()
    assert prior.blend < 0
    prior.project_blend()
    assert prior.blend == 0
    optimizer.zero_grad(set_to_none=True)
    (-prior.blend.clamp(0, 1)).backward()
    optimizer.step()
    prior.project_blend()
    assert prior.blend == .5


def test_fixed_carrier_blend_trains_prior_on_the_waveform_without_gradients_to_blend():
    from experiments.pamf_lora_main.w24_observation_residual import WienerCarrierPriorRefinement, nominal_chirp

    head = WienerCarrierPriorRefinement(torch.nn.Identity())
    clean = nominal_chirp().repeat(8)[None]
    observed = clean + .1 * torch.randn_like(clean)
    removed = .3 * (observed - clean)
    variance = torch.tensor([-4.])
    head.refinement.use_fixed_blend()
    edit = head.correction(observed, removed, variance)[0]
    target = observed - clean - removed
    (edit - target).abs().square().mean().backward()
    assert head.refinement.context[-1].weight.grad.abs().sum() > 0
    assert head.refinement.blend == .5 and head.refinement.blend.grad is None


def test_middle_quadrature_interventions_keep_each_dose_and_reproduce_joint_direction():
    from experiments.pamf_lora_main.w24_observation_direction_audit import (
        middle_band_swaps, middle_quadrature_edits, split_local_quadrature,
    )
    from experiments.pamf_lora_main.w24_observation_residual import nominal_chirp

    chirp = nominal_chirp()
    phase = torch.arange(len(chirp), dtype=torch.float64) * (2 * torch.pi / len(chirp))
    radial = chirp * torch.cos(12 * phase).to(chirp.real.dtype)
    tangent = 1j * chirp * torch.sin(19 * phase).to(chirp.real.dtype)
    far = chirp * torch.cos(45 * phase).to(chirp.real.dtype)
    baseline, radial, tangent, far = (x.repeat(8)[None] for x in (chirp, radial, tangent, far))
    learned = .2 * radial + .4 * tangent + .2 * far
    shape = -.3 * radial - .1 * tangent
    r, t = split_local_quadrature(learned, baseline)
    torch.testing.assert_close(r + t, learned)
    torch.testing.assert_close((r.conj() * t).real, torch.zeros_like(learned.real), atol=1e-7, rtol=0)
    edits, _ = middle_quadrature_edits(learned, shape, baseline, chirp)
    expected = (-.2 * radial + .4 * tangent, .2 * radial - .4 * tangent, -.2 * radial - .4 * tangent)
    for result, replacement in zip(edits[:3], expected, strict=True):
        torch.testing.assert_close(result, replacement + .2 * far)
        torch.testing.assert_close(result.abs().square().sum(-1), learned.abs().square().sum(-1))
    existing, _ = middle_band_swaps(learned, learned, shape, baseline, chirp)
    torch.testing.assert_close(edits[3], existing[2])
    torch.testing.assert_close(edits[4], existing[3])


def test_middle_phase_projection_keeps_only_the_tangent_part_of_the_mid_band():
    from experiments.pamf_lora_main.w24_observation_residual import middle_phase_edit, nominal_chirp

    chirp = nominal_chirp()
    angle = torch.arange(len(chirp), dtype=torch.float64) * (2 * torch.pi / len(chirp))
    medium = (.2j * torch.sin(17 * angle)).to(chirp.dtype)
    contaminant = (.4 * torch.cos(13 * angle) + .3j * torch.cos(50 * angle)).to(chirp.dtype)
    baseline = chirp.repeat(8)[None]
    result = middle_phase_edit((chirp * (medium + contaminant)).repeat(8)[None], baseline, chirp)
    torch.testing.assert_close(result, (chirp * medium).repeat(8)[None])
    torch.testing.assert_close((result * baseline.conj()).real, torch.zeros_like(result.real), atol=1e-7, rtol=0)


def test_phase_span_keeps_standalone_and_complementary_edits_recombinable():
    from experiments.pamf_lora_main.w24_observation_direction_audit import phase_span_edits
    from experiments.pamf_lora_main.w24_observation_residual import nominal_chirp

    chirp = nominal_chirp()
    angle = torch.arange(len(chirp), dtype=torch.float64) * (2 * torch.pi / len(chirp))
    middle = (1j * torch.sin(17 * angle)).to(chirp.dtype)
    outer = (1j * torch.cos(3 * angle)).to(chirp.dtype)
    amplitude = torch.cos(13 * angle).to(chirp.dtype)
    baseline = chirp.repeat(8)[None]
    target = (chirp * (.7 * middle + .4 * outer + .2 * amplitude)).repeat(8)[None]
    learned = (chirp * (-.2 * middle)).repeat(8)[None]
    values, _ = phase_span_edits(learned, target, baseline, chirp)
    torch.testing.assert_close(values[1], -learned)
    torch.testing.assert_close(values[2] + values[4], values[5])
    torch.testing.assert_close(values[5] + values[6], target)
    torch.testing.assert_close(values[3], values[2] + values[6])


def test_full_phase_branch_preserves_low_and_high_phase_around_the_same_baseline():
    from experiments.pamf_lora_main.w24_observation_residual import (
        WienerJointShapeRefinement, WienerPhaseDirectionRefinement, WienerSpectralDirectionRefinement, nominal_chirp,
    )

    parent = WienerSpectralDirectionRefinement(WienerJointShapeRefinement(torch.nn.Identity()))
    chirp = nominal_chirp()
    baseline = chirp.repeat(8)[None]
    angle = torch.arange(len(chirp), dtype=torch.float64) * (2 * torch.pi / len(chirp))
    phase = (1j * (.1 * torch.sin(3 * angle) + .2 * torch.cos(17 * angle) + .3 * torch.sin(47 * angle))).to(chirp.dtype)
    amplitude = .2 * torch.cos(18 * angle).to(chirp.dtype)
    edit = (chirp * (phase + amplitude)).repeat(8)[None]
    head = WienerPhaseDirectionRefinement(parent, full_band=True)
    torch.testing.assert_close(head.project_phase(edit, baseline), (chirp * phase).repeat(8)[None])


def test_protected_outer_edit_keeps_middle_coefficients_and_complex_gain():
    from experiments.pamf_lora_main.w24_observation_residual import (
        carrier_band_coordinates, nominal_chirp, protected_outer_edit,
    )

    chirp = nominal_chirp()
    angle = torch.arange(len(chirp), dtype=torch.float32) * (2 * torch.pi / len(chirp))
    reference = (chirp * (1 + .2 * torch.exp(1j * 43 * angle))).repeat(8)[None]
    candidate = (chirp * (.2 * torch.exp(1j * 16 * angle) + .3 * torch.exp(1j * 41 * angle))).repeat(8)[None]
    edit = protected_outer_edit(candidate, reference, chirp)
    spectrum, (_, middle, _) = carrier_band_coordinates(edit, reference, chirp)
    assert edit.abs().mean() > .2
    torch.testing.assert_close(spectrum * middle, torch.zeros_like(spectrum), atol=2e-6, rtol=0)
    overlap = (edit * reference.conj()).unflatten(-1, (8, len(chirp))).mean(-1)
    torch.testing.assert_close(overlap, torch.zeros_like(overlap), atol=1e-7, rtol=0)


@pytest.mark.parametrize('split', [False, True])
def test_outer_phase_head_starts_at_its_frozen_middle_parent(split):
    from experiments.pamf_lora_main.w24_observation_residual import (
        WienerJointShapeRefinement, WienerOuterPhaseRefinement, WienerPhaseDirectionRefinement,
        WienerSpectralDirectionRefinement, WienerSplitOuterPhaseRefinement, nominal_chirp,
    )

    class Root(torch.nn.Module):
        def residual_and_baseline(self, observed, predicted):
            removed = .25 * (observed - predicted)
            return removed, observed - removed, observed.real.new_full((len(observed),), -5.)

    spectral = WienerSpectralDirectionRefinement(WienerJointShapeRefinement(Root()))
    middle = WienerPhaseDirectionRefinement(spectral)
    with torch.no_grad():
        middle.refinement['calibration'][-1].bias[0] = .3
        middle.refinement['shape'][-1].weight.normal_(std=.02)
    constructor = WienerSplitOuterPhaseRefinement if split else WienerOuterPhaseRefinement
    head = constructor(middle)
    predicted = nominal_chirp().repeat(8)[None]
    observed = predicted + .08 * torch.randn_like(predicted)
    torch.testing.assert_close(head(observed, predicted), middle(observed, predicted), atol=0, rtol=0)
    assert not any(t.requires_grad for t in head.parent.parameters())
    assert all(t.requires_grad for t in head.refinement.parameters())
    if split:
        removed, variance = head.parent_terms(observed, predicted)
        directions, gains, _ = head.split_phase_terms(observed, predicted, removed, variance)
        assert len(directions) == 3 and gains.shape == (1, 3)
        torch.testing.assert_close(gains, torch.zeros_like(gains))


def test_outer_subband_split_preserves_gain_and_tracks_cross_band_remainder():
    from experiments.pamf_lora_main.w24_observation_residual import (
        carrier_band_coordinates, nominal_chirp, protected_outer_edit, protected_outer_split,
    )

    chirp = nominal_chirp()
    angle = torch.arange(len(chirp), dtype=torch.float32) * (2 * torch.pi / len(chirp))
    reference = (chirp * (1 + .2 * torch.exp(1j * 43 * angle))).repeat(8)[None]
    raw = (chirp * (.4 + .3 * torch.exp(1j * 4 * angle) + .6 * torch.exp(1j * 43 * angle)
                    + .2 * torch.exp(1j * 47 * angle))).repeat(8)[None]
    learned = protected_outer_edit(raw, reference, chirp)
    near, far, remainder = protected_outer_split(learned, reference, chirp)
    assert min(near.abs().mean(), far.abs().mean(), remainder.abs().mean()) > .05
    torch.testing.assert_close(near + far + remainder, learned)
    for component in (near, far, remainder):
        overlap = (component * reference.conj()).unflatten(-1, (8, len(chirp))).mean(-1)
        torch.testing.assert_close(overlap, torch.zeros_like(overlap), atol=1e-7, rtol=0)
    for component, band in ((near, 0), (far, 2)):
        spectrum, masks = carrier_band_coordinates(component, reference, chirp)
        torch.testing.assert_close(spectrum * ~masks[band], torch.zeros_like(spectrum), atol=3e-6, rtol=0)


def test_split_phase_dose_calibration_weights_the_visible_window():
    from experiments.pamf_lora_main.w24_observation_private_fit import EDGE, aperture_calibrated_gain

    class Aperture:
        def aperture(self, x):
            return x.reshape(1, 1, -1)

    estimate = torch.ones(1, 2 * EDGE + 16, dtype=torch.complex64, requires_grad=True)
    target = torch.full_like(estimate, .2)
    target[:, :16] = 1
    gain = aperture_calibrated_gain(Aperture(), estimate, target)
    assert .65 < gain.item() < 1
    assert not gain.requires_grad


def test_split_outer_exchange_separates_dose_from_direction():
    from experiments.pamf_lora_main.w24_observation_direction_audit import split_outer_exchange_edits
    from experiments.pamf_lora_main.w24_observation_residual import nominal_chirp

    chirp = nominal_chirp()
    angle = torch.arange(len(chirp), dtype=torch.float32) * (2 * torch.pi / len(chirp))
    near = (chirp * torch.exp(1j * 4 * angle)).repeat(8)[None]
    far = (chirp * torch.exp(1j * 47 * angle)).repeat(8)[None]
    baseline = (chirp * (1 + .2 * torch.exp(1j * 53 * angle))).repeat(8)[None]
    old = .2 * near + .3 * far
    new = -.4 * near + .6j * far
    exact = -.5 * near - .6 * far
    values, moments = split_outer_exchange_edits(old, new, exact, baseline, chirp)
    torch.testing.assert_close(values[0], -.2 * near + .3 * far)
    torch.testing.assert_close(values[1], .2 * near + .3j * far)
    torch.testing.assert_close(values[2], -.2 * near + .3j * far)
    torch.testing.assert_close(values[3], .4 * near + .6 * far)
    torch.testing.assert_close(values[4], new)
    torch.testing.assert_close(moments[:, 0], moments[:, 4])
    torch.testing.assert_close(moments[:, 2], moments[:, 5])
    zero = torch.zeros_like(old)
    empty_values, empty_moments = split_outer_exchange_edits(zero, new, exact, baseline, chirp)
    assert torch.equal(empty_values[3], zero)
    assert torch.equal(empty_moments[:, 10:], torch.ones_like(empty_moments[:, 10:]))


def test_outer_redraw_audit_preserves_doses_and_uses_independent_half_bias(monkeypatch):
    from types import SimpleNamespace

    from experiments.pamf_lora_main import w24_observation_direction_audit as audit
    from experiments.pamf_lora_main.w24_observation_residual import chirp_shape, nominal_chirp, protected_outer_phase

    chirp = nominal_chirp()
    angle = torch.arange(len(chirp), dtype=torch.float64) * (2 * torch.pi / len(chirp))
    tones = [(k * angle).cos().float() for k in (4, 47, 53)]
    baseline = (chirp * (1 + .1 * tones[2])).repeat(8)[None]
    near, far = ((1j * chirp * tone).repeat(8)[None] for tone in tones[:2])
    learned = .2 * near + .3 * far
    error = .4 * near + .6 * far
    half_a = .6 * near + .4 * far
    half_b = .6 * near - .1 * far
    edits, moments = audit.outer_redraw_edits(learned, error, (half_a, half_b), baseline, chirp)
    torch.testing.assert_close(edits[0], learned, atol=1e-6, rtol=0)
    torch.testing.assert_close(edits[1], learned, atol=1e-6, rtol=0)
    torch.testing.assert_close(edits[2], learned, atol=1e-6, rtol=0)
    torch.testing.assert_close(edits[3], learned, atol=3e-6, rtol=0)
    torch.testing.assert_close(edits[4], -.2 * near + .3 * far, atol=1e-6, rtol=0)
    torch.testing.assert_close(edits[5], -.2 * near + .3 * far, atol=1e-6, rtol=0)
    torch.testing.assert_close(edits[6], .6 * near + .15 * far, atol=1e-6, rtol=0)
    exact = protected_outer_phase(chirp_shape(error, baseline), baseline, chirp)
    torch.testing.assert_close(edits[6] + edits[7], exact, atol=1e-7, rtol=0)
    torch.testing.assert_close(moments[0, :4], torch.tensor([.08, .18, .18, -.02]), atol=1e-6, rtol=0)

    scale = torch.full((1, 1), 1.25)
    raw = baseline * scale
    zeros = torch.zeros_like(baseline)
    head = SimpleNamespace(chirp=chirp, parent_terms=lambda draw, predicted: (zeros, None))
    monkeypatch.setattr(audit, 'response_terms', lambda *args: (scale, baseline, zeros, learned, None, None, error))
    monkeypatch.setattr(audit, 'observation_context', lambda dura, wave: (scale, wave / scale, wave))
    monkeypatch.setattr(audit, 'offband_power', lambda wave: torch.ones(wave.shape[0]))
    repeated, diag = audit.outer_redraw_readouts(head, None, 0., raw, (baseline - error) * scale, raw, raw)
    sounds = dict(zip(audit.OUTER_REDRAW_MODES, repeated, strict=True))
    assert torch.equal(sounds['innovation_near_matched'], sounds['learned'])
    assert torch.equal(sounds['innovation_both_matched'], sounds['learned'])
    assert torch.equal(sounds['full_innovation'], sounds['r55'])
    assert torch.count_nonzero(diag[:, 4:6]) == 0


def test_near_noise_ladder_reuses_the_noise_direction_and_protects_other_bands():
    from experiments.pamf_lora_main.w24_observation_private_fit import half_noise_view, near_noise_response
    from experiments.pamf_lora_main.w24_observation_residual import (
        WienerNearPhaseRefinement, carrier_band_coordinates, nominal_chirp,
    )

    chirp = nominal_chirp()
    phase = torch.arange(len(chirp), dtype=torch.float64) * (2 * torch.pi / len(chirp))
    near, middle, far = ((1j * chirp * (phase * tone).cos().float()).repeat(8)[None] for tone in (4, 21, 47))
    signal = chirp.repeat(8)[None]
    received = signal + near + middle + far
    partial = half_noise_view(received, signal)
    torch.testing.assert_close(partial - signal, (received - signal) * .5)
    stage = object.__new__(WienerNearPhaseRefinement)
    torch.nn.Module.__init__(stage)
    stage.register_buffer('chirp', chirp)
    projection = stage.project_phase(near + middle + far, signal)
    torch.testing.assert_close(projection, near, atol=1e-6, rtol=0)
    spectrum, (mask, _, _) = carrier_band_coordinates(projection, signal, chirp)
    assert spectrum.masked_select(~mask).abs().max() < 1e-6
    assert (projection * signal.conj()).reshape(1, 8, -1).mean(-1).abs().max() < 1e-6

    # The weaker view uses a different IQ scale. Remapped into the full view,
    # equal relative corrections must cancel along with the fixed signal.
    ratio = torch.tensor([[.8]])
    change, target = near_noise_response(stage, signal, (near, received),
                                        (near / ratio, received / ratio), ratio)
    torch.testing.assert_close(change, torch.zeros_like(change), atol=1e-6, rtol=0)
    torch.testing.assert_close(target, torch.zeros_like(target), atol=1e-6, rtol=0)
    _, target = near_noise_response(stage, signal, (near, received),
                                    (near / ratio, partial / ratio), ratio)
    torch.testing.assert_close(target, near * .5, atol=1e-6, rtol=0)


def test_peer_signal_prior_excludes_the_local_chirp_even_with_active_decoder():
    from experiments.pamf_lora_main.w24_peer_signal_prior import LeaveOneOutChirpPrior

    torch.manual_seed(61)
    model = LeaveOneOutChirpPrior()
    aligned = torch.randn(2, 8, 64, dtype=torch.complex64)
    changed = aligned.clone()
    changed[:, 3] = 2 * changed[:, 3] + .7j
    with torch.no_grad():
        model.decode[-1].weight.normal_(std=.03)
        first = model(aligned)
        second = model(changed)
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a[:, 3], b[:, 3])
    assert not torch.equal(first[0][:, 4], second[0][:, 4])
    assert first[1].min() > .015


def test_peer_signal_stage_aligned_phase_edit_preserves_the_frozen_response():
    from experiments.pamf_lora_main.w24_peer_signal_prior import WienerPeerSignalPrior

    class FixedParent(torch.nn.Module):
        def residual_and_baseline(self, observed, predicted):
            return .1 * observed, predicted, observed.real.new_full((observed.shape[0],), -1.)

    stage = WienerPeerSignalPrior(FixedParent())
    phase = (2 * torch.pi) * stage.time
    bins = torch.arange(8) - 4.2
    carrier = torch.exp(1j * bins[:, None] * phase)
    baseline = (stage.chirp * carrier).flatten()[None]
    frame, _ = stage.carrier_frame(baseline)
    aligned = stage.dechirp(baseline) / frame
    assert (aligned - 1).abs().amax() < .1
    raw = baseline.clone()
    raw[:, :stage.time.shape[0]] *= 1 + .2j * phase.sin()
    removed = stage(raw, baseline)
    assert torch.equal(removed, .1 * raw)

    with torch.no_grad():
        stage.refinement['gate'][-1].bias.fill_(.5)
    correction = stage(raw, baseline) - removed
    measured = raw - removed
    overlap = correction * measured.conj()
    assert correction.abs().amax() > .001
    assert overlap.real.abs().amax() < 1e-6
    assert overlap.reshape(1, 8, -1).mean(-1).abs().amax() < 1e-6


def test_peer_signal_raw_gate_recovers_after_crossing_below_zero():
    from experiments.pamf_lora_main.w24_observation_private_fit import peer_signal_gate_risk

    proposal = torch.ones(1, 8, dtype=torch.complex64) * 1j
    raw = torch.full((1, 8), -.4, requires_grad=True)
    target = .7 * proposal
    assert torch.count_nonzero(raw.clamp(0, 1)) == 0
    gradient, = torch.autograd.grad(peer_signal_gate_risk(raw, proposal, target), raw)
    assert torch.all(gradient < 0)


def test_amplitude_oracle_and_gate_preserve_phase_endpoints_and_zero_update():
    from experiments.pamf_lora_main.w24_solver_amplitude import (
        SolverAmplitudeGate, amplitude_features, amplitude_gate_loss, amplitude_mix, optimal_amplitude_weight, windows,
    )
    from experiments.pamf_lora_main.w24_observation_residual import nominal_chirp

    observed = nominal_chirp().repeat(8)[None]
    measured = .8 * observed
    solver = measured.clone()
    solver[:, :128] = .5 * measured[:, :128]
    teacher = measured.clone()
    teacher[:, :64] *= .875
    teacher[:, 64:128] *= .375
    oracle, energy = optimal_amplitude_weight(measured, solver, teacher)
    torch.testing.assert_close(oracle[0, 0, :3], torch.tensor([.25, 1., 0.]))
    assert torch.count_nonzero(energy[:, 1:]) == 0

    features = amplitude_features(observed, measured, solver, measured, torch.zeros(1))
    gate = SolverAmplitudeGate()
    initial = gate(features)
    assert torch.equal(amplitude_mix(measured, solver, initial), solver)
    assert torch.equal(amplitude_mix(measured, solver, torch.zeros_like(initial)), measured)
    restored = amplitude_mix(measured, solver, oracle)
    torch.testing.assert_close(windows(restored)[0, 0, 0], windows(teacher)[0, 0, 0])
    assert (restored * measured.conj()).imag.abs().amax() < 1e-7

    over = torch.full_like(initial, 1.4, requires_grad=True)
    gradient, = torch.autograd.grad(amplitude_gate_loss(over, measured, solver, teacher), over)
    assert gradient[0, 0, 0] > 0 and gradient[0, 0, 2] == 0


@pytest.mark.parametrize(('flag', 'run_name', 'budget'), (
    ('solver_amplitude_gate', 'SOLVER_AMPLITUDE_RUN', 2560),
    ('multiscale_phase', 'MULTISCALE_PHASE_RUN', 4096),
    ('signature_phase', 'SIGNATURE_PHASE_RUN', 4096),
    ('signature_distill', 'SIGNATURE_DISTILL_RUN', 4096),
    ('signature_cross_channel', 'SIGNATURE_CHANNEL_RUN', 4096),
    ('recovery_cross_channel', 'RECOVERY_CHANNEL_RUN', 4096),
    ('complex_shape', 'MULTISCALE_COMPLEX_RUN', 4096),
    ('solver_received_gate', 'SOLVER_RECEIVED_RUN', 4096),
    ('received_unroll', 'RECEIVED_UNROLL_RUN', 4096),
    ('received_spectral_peer', 'SPECTRAL_PEER_RUN', 4096),
    ('received_continuation', 'RECEIVED_CONTINUATION_RUN', 4096),
    ('received_band_mixer', 'RECEIVED_BAND_MIXER_RUN', 4096),
    ('received_complement', 'RECEIVED_COMPLEMENT_RUN', 4096),
    ('received_proxy_margin', 'RECEIVED_PROXY_MARGIN_RUN', 4096),
))
def test_observation_extension_publishes_frozen_r31_contract(monkeypatch, flag, run_name, budget):
    import sys
    from pathlib import PurePosixPath
    from experiments.pamf_lora_main import publish, w24_observation_anchor_run as runner

    project = PurePosixPath('/tmp/amplitude-gate')
    monkeypatch.setattr(sys, 'argv', ['runner', 'publish', 'runtime.json', '--' + flag.replace('_', '-')])
    monkeypatch.setattr(runner, 'read', lambda _: dict(project=str(project), python='python', frozen_sources=[]))
    monkeypatch.setattr(publish, 'release_commit', lambda _: 'existing_commit')
    runtime = {}
    monkeypatch.setattr(publish, 'release', lambda root, output, rt, ssh: runtime.update(rt))
    runner.main()
    assert runtime['run_id'] == getattr(runner, run_name)
    assert runtime['train'] and runtime['phase_anchor'] and runtime[flag] and runtime['expanded_peer']
    assert runner.update_budget(runtime) == budget
    if flag in ('solver_received_gate', 'received_unroll', 'received_spectral_peer', 'received_continuation',
                'received_band_mixer', 'received_complement', 'received_proxy_margin'):
        frozen_parent = str(project / 'runs' / runner.MULTISCALE_COMPLEX_RUN)
        assert runtime['fit_root'] == frozen_parent and frozen_parent in runtime['external_releases']
        assert runtime['complex_shape'] and runtime['signature_distill'] and runtime['recovery_cross_channel']
        assert 'signature_source_root' not in runtime
    else:
        assert runtime['run_root'] == runtime['fit_root']
    if flag.startswith('signature'):
        assert runtime['multiscale_phase'] and runtime['signature_phase']
    if flag in ('signature_distill', 'signature_cross_channel', 'recovery_cross_channel', 'complex_shape'):
        teacher = str(project / 'runs' / runner.SIGNATURE_PHASE_RUN)
        assert runtime['signature_source_root'] == teacher
        assert f'{teacher}/fit.json' in runtime['external_releases']
    if flag in ('recovery_cross_channel', 'complex_shape'):
        assert runtime['signature_distill'] and not runtime['signature_cross_channel']
    if flag == 'complex_shape':
        assert runtime['recovery_cross_channel'] and runtime['multiscale_phase']
    if flag in ('received_band_mixer', 'received_complement', 'received_proxy_margin'):
        assert runtime['continuation_root'].endswith(runner.RECEIVED_CONTINUATION_RUN)
        assert runtime['continuation_root'] in runtime['external_releases']
    if flag in ('received_complement', 'received_proxy_margin'):
        assert runtime['band_mixer_root'].endswith(runner.RECEIVED_BAND_MIXER_RUN)
        assert runtime['band_mixer_root'] in runtime['external_releases']
    if flag == 'received_proxy_margin':
        assert runtime['complement_root'].endswith(runner.RECEIVED_COMPLEMENT_RUN)
        assert runtime['packet_comparator_root'].endswith(runner.SIGNATURE_CHANNEL_RUN)
        assert runtime['complement_root'] in runtime['external_releases']
        assert runtime['packet_comparator_root'] in runtime['external_releases']
    parent = str(project / 'runs' / runner.WIENER_SHAPE_RUN)
    assert runtime['wiener_shape_fit_root'] == parent and parent in runtime['external_releases']


def test_multiscale_phase_trains_both_fields_without_changing_chirp_gain():
    from experiments.pamf_lora_main.w24_multiscale_phase import MultiscalePhaseResidual

    class Parent(torch.nn.Module):
        def residual_and_baseline(self, raw, predicted):
            return .15 * raw, predicted, raw.real.new_zeros(raw.shape[0])

    torch.manual_seed(67)
    model = MultiscalePhaseResidual(Parent())
    raw = torch.randn(1, 8192, dtype=torch.complex64)
    measured = .85 * raw
    full = model(raw, .9 * raw)
    assert torch.equal(full, .15 * raw)
    known = model.phase_target(torch.randn_like(raw), measured)
    (full - .15 * raw - known).abs().square().mean().backward()
    assert all(torch.count_nonzero(m.output.weight.grad) for m in model.refinement.values())

    with torch.no_grad():
        model.refinement['temporal'].output.bias.fill_(.5)
        model.refinement['spectral'].output.bias.fill_(.3)
        edit = model(raw, .9 * raw) - .15 * raw
    assert edit.abs().max() > .001
    overlap = edit * measured.conj()
    assert overlap.real.abs().max() < 2e-7
    assert overlap.reshape(1, 8, -1).mean(-1).abs().max() < 1e-7
    assert (edit.reshape(1, 8, -1).norm(dim=-1) <= (.15 * raw).reshape(1, 8, -1).norm(dim=-1) + 2e-6).all()


def test_source_signature_removes_carrier_trend_and_provides_frozen_input_gradient():
    from experiments.pamf_lora_main.w24_source_signature import SourceSignature, pair_loss, signature_alignment

    torch.manual_seed(68)
    iq = torch.randn(3, 8, 64, dtype=torch.complex64)
    shift = torch.exp(1j * (.13 * torch.arange(64) + torch.arange(8)[:, None]))
    teacher = SourceSignature().eval().requires_grad_(False)
    left = teacher(iq)
    unchanged = teacher(iq * shift * torch.linspace(.6, 2., 8)[:, None])
    torch.testing.assert_close(left, unchanged, atol=2e-6, rtol=0)
    assert pair_loss(left, left) < pair_loss(left, left.roll(1, dims=0))

    offset = torch.randn(iq.shape) * .2
    estimate = (iq * torch.exp(1j * offset)).requires_grad_()
    signature_alignment(teacher, estimate, iq).backward()
    assert torch.isfinite(estimate.grad).all() and estimate.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())


def test_source_signature_geometry_is_stationary_at_simulator_reference():
    from experiments.pamf_lora_main.w24_source_signature import SourceSignature, signature_geometry

    torch.manual_seed(69)
    teacher = SourceSignature().eval().requires_grad_(False)
    reference = torch.randn(4, 8, 64, dtype=torch.complex64)
    exact = reference.clone().requires_grad_()
    value = signature_geometry(teacher, exact, reference)
    gradient, = torch.autograd.grad(value, exact)
    assert value.abs() < 1e-6 and gradient.abs().max() < 1e-7

    changed = (reference + .3 * torch.randn_like(reference)).requires_grad_()
    mismatch = signature_geometry(teacher, changed, reference)
    gradient, = torch.autograd.grad(mismatch, changed)
    assert mismatch > value and gradient.abs().sum() > 0


def test_signature_holdout_retrieves_only_among_same_receiver_packets():
    from experiments.pamf_lora_main.w24_multiscale_phase_fit import signature_retrieval

    first = torch.eye(4)
    # Out-of-group examples score higher than each match and must be ignored.
    second = .6 * first + .8 * first.roll(2, dims=0)
    receiver = torch.tensor([0, 0, 1, 1])
    allowed = receiver[:, None] == receiver
    recorded = signature_retrieval(first, second, allowed)
    assert recorded['same_receiver_top1'] == 1.
    assert recorded['same_receiver_other_packet_cosine'] == 0.
    assert recorded['same_packet_cosine'] == pytest.approx(.6)


def test_recovery_channel_view_uses_its_own_exact_waveform_and_preserves_clean(monkeypatch):
    import numpy as np
    from experiments.pamf_lora_main import w24_multiscale_phase_fit as fit

    source = np.full(4, .5j, dtype=np.complex64)
    exact_a = np.full_like(source, 1j)
    exact_b = np.full_like(source, 2j)
    noise = np.full_like(source, .25)
    packet = ('same-source-id', 'same-receiver', source)

    def components(namespace, scene, record):
        assert namespace == fit.TRAIN_NAMESPACE and record is packet and scene == 'practical_low_urban'
        return exact_a + noise, exact_a

    def trace(z, scene, receiver, identity, namespace, *, realization):
        assert z is source and scene == 'practical_low_urban'
        assert (receiver, identity, namespace, realization) == (
            packet[1], packet[0], fit.TRAIN_NAMESPACE, 'recovery-train-peer',
        )
        return exact_b + noise, exact_b, noise

    monkeypatch.setattr(fit, 'components', components)
    monkeypatch.setattr(fit, 'trace_components', trace)
    monkeypatch.setattr(fit, 'student_noise_amplitude', lambda _: .65)
    a, b, target_a, target_b = fit.recovery_views('practical_low_urban', packet, cross_channel=True)
    np.testing.assert_array_equal(a, exact_a + noise)
    np.testing.assert_allclose(b - target_b, .65 * noise)
    np.testing.assert_array_equal(target_a, exact_a)
    np.testing.assert_array_equal(target_b, exact_b)

    def independent_views(scene, record):
        assert scene == 'clean' and record is packet
        return source, source, source

    monkeypatch.setattr(fit, 'independent_views', independent_views)
    clean = fit.recovery_views('clean', packet, cross_channel=True)
    assert all(np.array_equal(value, source) for value in clean)


def test_phase_ceiling_is_native_l2_projection_at_each_chirp_radius():
    from experiments.pamf_lora_main.w24_phase_ceiling_audit import exact_edits

    measured = torch.ones(1, 2 * 1024, dtype=torch.complex64)
    error = torch.tensor([1 + 3j, -1 - 3j]).repeat(1024)[None] + (2 + 1j)
    measured_exact = measured - error
    removed = torch.cat((torch.full((1024,), .5), torch.full((1024,), 5.)))[None]
    learned = torch.full_like(measured, .25j)
    matched, capped, phase, capped_shape, shape = (value.reshape(2, 1024) for value in
                                                  exact_edits(measured, measured_exact, removed, learned))
    torch.testing.assert_close(phase.real, torch.zeros_like(phase.real))
    torch.testing.assert_close(phase.imag[:, ::2], torch.full_like(phase.imag[:, ::2], 3.))
    torch.testing.assert_close(capped.mean(-1), torch.zeros(2, dtype=torch.complex64))
    torch.testing.assert_close(capped.abs().mean(-1), torch.tensor([.5, 3.]))
    torch.testing.assert_close(matched.abs().mean(-1), torch.tensor([.25, .25]))
    torch.testing.assert_close(capped_shape.abs().mean(-1), torch.tensor([.5, 10.**.5]))
    torch.testing.assert_close(shape.real[:, ::2], torch.ones_like(shape.real[:, ::2]))


def test_multiscale_complex_uses_signed_feasible_amplitude_and_phase():
    from experiments.pamf_lora_main.w24_multiscale_phase import MultiscalePhaseResidual
    from experiments.pamf_lora_main.w24_multiscale_phase_fit import balanced_complex_error, phase_update
    from experiments.pamf_lora_main.w24_observation_residual import split_local_quadrature

    class Parent(torch.nn.Module):
        def residual_and_baseline(self, raw, predicted):
            return .15 * raw, predicted, raw.real.new_zeros(raw.shape[0])

    torch.manual_seed(73)
    model = MultiscalePhaseResidual(Parent(), complex_shape=True)
    raw = torch.randn(1, 8192, dtype=torch.complex64)
    predicted = .85 * raw
    removed, variance = model.parent_terms(raw, predicted)
    exact = .7 * raw + .3 * torch.randn_like(raw)
    measured, edit, target = phase_update(model, (raw, predicted, removed, variance, exact))
    assert torch.equal(model(raw, predicted), removed)
    assert torch.count_nonzero(edit) == 0
    assert all(part.abs().max() > .001 for part in split_local_quadrature(target, measured))
    radius = removed.reshape(1, 8, -1).norm(dim=-1)
    assert (target.reshape(1, 8, -1).norm(dim=-1) <= radius * (1 + 2e-6)).all()
    assert balanced_complex_error(target, target, measured).item() == 0.
    assert balanced_complex_error(-target, target, measured).item() > 1.
    balanced_complex_error(edit, target, measured).mean().backward()
    gradient = model.refinement['temporal'].output.weight.grad
    assert torch.isfinite(gradient).all() and all(torch.count_nonzero(g) for g in gradient)

    with torch.no_grad():
        model.refinement['temporal'].output.bias.fill_(.5)
        _, edit, _ = phase_update(model, (raw, predicted, removed, variance, exact))
    parts = split_local_quadrature(edit, measured)
    assert all(part.abs().max() > .001 for part in parts)
    assert (edit * measured.conj()).reshape(1, 8, -1).mean(-1).abs().max() < 2e-7


def test_solver_received_projection_uses_action_and_enforces_bounds_after_mixing():
    from experiments.pamf_lora_main.w24_solver_amplitude import mix_received_update, project_received_update, windows

    def action(latent):
        return 2j * latent

    torch.manual_seed(74)
    measured = torch.randn(2, 2048, dtype=torch.complex64)
    removed = .2 * torch.randn_like(measured)
    latent = measured / 2j
    assert torch.equal(project_received_update(action, latent, measured, removed), measured)

    altered = latent + .4 * torch.randn_like(latent)
    proposal = project_received_update(action, altered, measured, removed)
    weights = torch.linspace(0, 1, 16).expand_as(windows(measured)[..., 0])
    assert torch.equal(mix_received_update(measured, proposal, removed, torch.zeros_like(weights)), measured)
    output = mix_received_update(measured, proposal, removed, weights)
    edit = (output - measured).unflatten(-1, (2, 1024))
    assert torch.count_nonzero(edit)
    overlap = (edit * measured.unflatten(-1, (2, 1024)).conj()).mean(-1)
    assert overlap.abs().max() < 2e-7
    assert (edit.norm(dim=-1) <= .25 * removed.unflatten(-1, (2, 1024)).norm(dim=-1) + 1e-6).all()


def test_received_unroll_stages_share_the_original_complex_gain_and_noise_budget():
    from experiments.pamf_lora_main.w24_received_unroll import ReceivedResidualUnroll

    torch.manual_seed(75)
    anchor = torch.randn(2, 8192, dtype=torch.complex64)
    removed = .15 * torch.randn_like(anchor)
    observed = anchor + removed
    solver = ReceivedResidualUnroll()
    first, second = solver(observed, anchor, removed)
    assert torch.equal(first, anchor) and torch.equal(second, anchor)

    reference = anchor + .04 * torch.randn_like(anchor)
    ((first - reference).abs().square().mean() + (second - reference).abs().square().mean()).backward()
    for branch in (solver.temporal, solver.spectral):
        gradient = branch.output.weight.grad
        assert gradient.isfinite().all() and torch.count_nonzero(gradient)
    with torch.no_grad():
        solver.temporal.output.bias.fill_(.2)
        first, second = solver(observed, anchor, removed)
    assert not torch.equal(first, anchor) and not torch.equal(second, first)
    shape = anchor.unflatten(-1, (8, 1024))
    limit = removed.unflatten(-1, (8, 1024)).norm(dim=-1)
    for estimate in (first, second):
        change = (estimate - anchor).reshape_as(shape)
        assert (change * shape.conj()).mean(-1).abs().max() < 2e-7
        assert (change.norm(dim=-1) <= limit * (1 + 2e-6)).all()
    assert all(torch.equal(wave, anchor) for wave in solver(anchor, anchor, torch.zeros_like(anchor)))


def test_received_spectral_peer_masks_self_and_keeps_r73_constraints():
    from experiments.pamf_lora_main.w24_received_spectral_peer import CHANNELS, ReceivedSpectralPeer

    torch.manual_seed(76)
    model = ReceivedSpectralPeer()
    tokens = torch.randn(2, 4, 8, CHANNELS)
    weights = model.peer.weights(tokens)
    assert torch.count_nonzero(weights.diagonal(dim1=-2, dim2=-1)) == 0
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))

    anchor = torch.randn(2, 8192, dtype=torch.complex64)
    removed = .2 * torch.randn_like(anchor)
    observed = anchor + removed
    private, joint = model(observed, anchor, removed)
    assert torch.equal(private, anchor) and torch.equal(joint, anchor)
    ((joint - observed).abs().square().mean() + (private - observed).abs().square().mean()).backward()
    assert model.private.weight.grad.isfinite().all() and torch.count_nonzero(model.private.weight.grad)
    assert model.joint[-1].weight.grad.isfinite().all() and torch.count_nonzero(model.joint[-1].weight.grad)

    with torch.no_grad():
        model.private.weight.normal_(std=.1)
        model.joint[-1].weight.normal_(std=.1)
        private, joint = model(observed, anchor, removed)
        modified_anchor = anchor.clone()
        modified_anchor[:, 1024:] += .2j
        next_private, next_joint = model(observed, modified_anchor, observed - modified_anchor)
    torch.testing.assert_close(private[:, :1024], next_private[:, :1024])
    assert (joint[:, :1024] - next_joint[:, :1024]).abs().max() > 1e-6
    base = anchor.unflatten(-1, (8, 1024))
    radius = removed.unflatten(-1, (8, 1024)).norm(dim=-1)
    for out in (private, joint):
        edit = (out - anchor).reshape_as(base)
        assert (edit * base.conj()).mean(-1).abs().max() < 2e-7
        assert (edit.norm(dim=-1) <= radius * (1 + 2e-6)).all()


def test_received_continuation_uses_the_informed_state_without_exceeding_the_fixed_budget():
    from experiments.pamf_lora_main.w24_received_continuation import ReceivedContinuation, replay_state

    torch.manual_seed(77)
    anchor = torch.randn(2, 8192, dtype=torch.complex64)
    removed = .2 * torch.randn_like(anchor)
    observed = anchor + removed
    model = ReceivedContinuation()
    context = model.context(observed, anchor)
    direct, resumed = model(observed, anchor, removed)
    assert torch.equal(direct, anchor) and torch.equal(resumed, anchor)

    wanted = anchor + model.constrain(.04 * torch.randn_like(anchor), anchor, removed)
    inferred = anchor + model.constrain(.08 * torch.randn_like(anchor), anchor, removed)
    halfway, progress = replay_state(anchor, inferred, wanted, step=2)
    assert progress == .5
    torch.testing.assert_close(halfway, anchor + progress * ((wanted - anchor) + (inferred - anchor)) * .5)

    completion = model.endpoint(halfway.detach(), anchor, removed, context, progress)
    ((completion - wanted).abs().square().mean()).backward()
    for field in (model.temporal, model.spectral):
        assert field.output.weight.grad.isfinite().all()
        assert torch.count_nonzero(field.output.weight.grad)
    with torch.no_grad():
        model.temporal.output.weight.normal_(std=.1)
        model.spectral.output.weight.normal_(std=.1)
        direct, resumed = model(observed, anchor, removed)
    assert not torch.equal(resumed, direct)
    base = anchor.unflatten(-1, (8, 1024))
    radius = removed.unflatten(-1, (8, 1024)).norm(dim=-1)
    for out in (direct, resumed):
        edit = (out - anchor).reshape_as(base)
        assert (edit * base.conj()).mean(-1).abs().max() < 2e-7
        assert (edit.norm(dim=-1) <= radius * (1 + 2e-6)).all()
    assert all(torch.equal(wave, anchor) for wave in model(observed, anchor, torch.zeros_like(removed)))


def test_received_band_mixer_uses_a_feasible_direction_and_quadratic_risk():
    from experiments.pamf_lora_main.w24_received_band_mixer import (
        ReceivedBandMixer, band_quadratic, band_risk, minimize_band_risk,
    )

    torch.manual_seed(78)
    model = ReceivedBandMixer()
    anchor = torch.randn(2, 8192, dtype=torch.complex64)
    noise = .12 * torch.randn_like(anchor)
    alternatives = (anchor + .2 * torch.randn_like(anchor), anchor + .2 * torch.randn_like(anchor))
    features, basis = model.fields(anchor, noise, alternatives)
    shared, local = model(features)
    for weight in (shared, local):
        assert torch.equal(model.reconstruct(anchor, basis, weight), anchor)
    weight = torch.rand(2, 8, 3, 2)
    weight = weight / weight.sum(-1, keepdim=True)
    combined = model.reconstruct(anchor, basis, weight)
    edit = (combined - anchor).unflatten(-1, (8, 1024))
    assert (edit * anchor.reshape_as(edit).conj()).mean(-1).abs().max() < 2e-7
    assert (edit.norm(dim=-1) <= noise.reshape_as(edit).norm(dim=-1) * (1 + 2e-6)).all()
    quiet_features, quiet_basis = model.fields(anchor, torch.zeros_like(noise), alternatives)
    assert quiet_features.isfinite().all()
    assert torch.equal(model.reconstruct(anchor, quiet_basis, weight), anchor)

    class Aperture:
        def aperture(self, wave):
            filtered = .35 * wave.roll(1, dims=-1) + .65 * wave
            return filtered.unflatten(-1, (8, 1024))[..., :432]

    frontend = Aperture()
    exact = anchor + .01 * torch.randn_like(anchor)
    quadratic = band_quadratic(frontend, anchor, basis, exact)
    predicted = band_risk(weight, quadratic)
    native = lambda x: x.abs().square().mean(-1)
    visible = lambda x: frontend.aperture(x)[..., :384].abs().square().mean((-2, -1))
    denominator = .25 * native(anchor - exact) + .75 * visible(anchor - exact) + 1e-5
    change = .25 * (native(combined - exact) - native(anchor - exact))
    change += .75 * (visible(combined - exact) - visible(anchor - exact))
    torch.testing.assert_close(predicted, change / denominator, atol=3e-5, rtol=3e-5)
    best = minimize_band_risk(quadratic)
    assert best.shape == weight.shape and (best >= 0).all()
    assert (best.sum(-1) <= 1 + 1e-6).all()
    assert (band_risk(best, quadratic) <= 0).all()


def test_received_complement_excludes_rank_deficient_real_directions():
    from experiments.pamf_lora_main.w24_received_complement import (
        ReceivedComplement, projection_frame, span_component,
    )

    torch.manual_seed(79)
    anchor = torch.randn(2, 8192, dtype=torch.complex64)
    raw = anchor + .2 * torch.randn_like(anchor)
    removed = raw - anchor
    a = anchor.unflatten(-1, (8, 1024))
    donor = ReceivedComplement.constrain(torch.randn_like(anchor), anchor, removed).reshape_as(a)
    basis = torch.stack((donor, donor, torch.zeros_like(donor)), dim=-2)
    frame = projection_frame(anchor, basis)
    for wave, expected in ((donor, donor), (1j * donor, torch.zeros_like(donor))):
        actual = span_component(wave.flatten(-2), frame)
        torch.testing.assert_close(actual, expected.flatten(-2), atol=1e-6, rtol=2e-6)
    weak = ReceivedComplement.constrain(torch.randn_like(anchor), anchor, removed).reshape_as(a)
    weak -= donor * (donor.conj() * weak).real.sum(-1, keepdim=True) / donor.abs().square().sum(-1, keepdim=True)
    weak *= donor.norm(dim=-1, keepdim=True) / weak.norm(dim=-1, keepdim=True)
    near_collinear = torch.stack((donor, donor + .008 * weak), dim=-2)
    near_frame = projection_frame(anchor, near_collinear)
    resolved = ((near_collinear[..., 1, :] - near_collinear[..., 0, :]) / .008).flatten(-2)
    torch.testing.assert_close(span_component(resolved, near_frame), resolved, atol=2e-6, rtol=2e-6)
    module = ReceivedComplement()
    outside, full = module(raw, anchor, removed, anchor, frame)
    assert torch.equal(outside, anchor) and torch.equal(full, anchor)
    target = anchor + 1j * donor.flatten(-2) * .2
    ((outside - target).abs().square().mean() + (full - target).abs().square().mean()).backward()
    assert torch.count_nonzero(module.output.weight.grad) and module.output.weight.grad.isfinite().all()
    with torch.no_grad():
        module.output.weight.normal_(std=.08)
        outside, full = module(raw, anchor, removed, anchor, frame)
    assert not torch.equal(full, anchor) and not torch.equal(outside, anchor)
    assert (span_component(outside - anchor, frame).abs().max() < 8e-7)
    for output in (outside, full):
        edit = (output - anchor).reshape_as(a)
        assert (edit * a.conj()).mean(-1).abs().max() < 2e-7
        assert (edit.norm(dim=-1) <= removed.reshape_as(a).norm(dim=-1) * (1 + 2e-6)).all()
