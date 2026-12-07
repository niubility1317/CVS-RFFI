
"""Source-only training on fixed-action pairs with independently simulated receiver noise."""

from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import tensor

from .observation_gain import (
    PHYSICAL_INVERSE_ANCHOR_RIDGE, POST_CORRECTION_NOISE_LIMIT,
    ObservationGainRestorer, frozen_noise_projection, noise_dose_error, relative_band_log_variance, rms,
)
from .shared_iq_restorer import apply_precision, delay_wave, observation_precision, power
from .shared_iq_restorer_train import schedule_batch


SCENES = ("practical_high", "practical_mid", "practical_low_suburban",
          "practical_high_urban", "practical_mid_urban", "practical_low_urban")


def simulate_packet(raw, sample_id, receiver, scene, causal, sample_hz, carrier_hz, policy, *,
                    split="fit", oracle=False, zero_context=False, native_metadata=False):
    if oracle and zero_context:
        raise ValueError("Oracle action replay is defined only for reflected context")
    if native_metadata and not oracle:
        raise ValueError("Native simulator metadata requires the action trace")
    from leo_practical.channel import ChannelStream, Config, receiver_for_session, stable_seed
    from .fixed_action_noise import replace_noise

    cfg = Config(fs_hz=sample_hz, fc_hz=carrier_hz, scenario=scene, processing_route="full",
                 mode="post_sync", equalization_enabled=False, reference_snr_db=policy["reference_snr_db"],
                 boundary="reflect")
    latency = cfg.fractional_delay_half_length
    if latency != 24:
        raise ValueError("The native timing recipe requires the fixed 24-sample simulator latency")
    level = np.sqrt(np.mean(np.abs(raw)**2))
    if not np.isfinite(level) or level <= 0.:
        raise ValueError("Expected a finite nonzero source IQ packet")
    raw = raw / level
    sample = np.pad(raw, (0, latency))
    keys = ("shared-observation-gain", split, scene, str(sample_id))
    stream = ChannelStream(cfg, stable_seed(policy["disturbance_seed"], *keys),
                           receiver_for_session(cfg, policy["receiver_seed"], str(receiver)))
    context = np.zeros(stream.history_size, dtype=sample.dtype) if zero_context else None
    original, meta, trace = stream.process(sample, preceding_context=context, return_traces=True, return_operator=True)
    second, signal = replace_noise(original, meta, trace, np.random.default_rng(
        stable_seed(policy["noise_seed"], *keys)))
    start = 0 if causal else latency
    aperture = slice(start, start + len(raw))
    observed = np.stack((original[aperture], second[aperture]))
    signal = signal[aperture]
    noise = observed - signal
    # Work in the common capture lattice. Constant phase is a gauge in the supervised target.
    canonical = np.pad(raw, (latency, 0), mode="reflect")[:len(raw)] if causal else raw
    dot = np.vdot(canonical, signal)
    phase = dot / abs(dot) if abs(dot) > 1e-8 else 1. + 0.j
    aligned = (raw * phase).astype(np.complex64)
    if not oracle:
        return raw, aligned, observed, signal, noise

    from scipy.sparse import csr_matrix
    from .physical_inverse import ReplayAction, full_kernels

    kernels = full_kernels(meta, trace)[aperture]
    coordinates = np.arange(start, start + len(raw))[:, None] - np.arange(kernels.shape[-1])
    reflect = np.pad(np.arange(len(sample)), (stream.history_size, 0), mode="reflect")
    indices = reflect[coordinates + stream.history_size]
    keep = (indices < len(raw)) & (kernels != 0)
    propagation = csr_matrix((kernels[keep], (np.nonzero(keep)[0], indices[keep])),
                             shape=(len(raw), len(raw)))
    agc = 10. ** (meta["agc_gain_db"] / 20.)
    if native_metadata:
        from .simulator_inversion import expected_noise_power

        action = ReplayAction(propagation, trace["operator_main"][aperture] * agc,
                              trace["operator_image"][aperture] * agc)
        np.testing.assert_allclose(action(raw), signal, atol=2e-6, rtol=2e-5)
        return raw, aligned, observed, signal, noise, action, expected_noise_power(meta, trace, aperture)

    # The oracle maps the same phase-aligned canonical coordinates as the fitted model.
    action = ReplayAction(propagation,
                          trace["operator_main"][aperture] * agc * phase.conjugate(),
                          trace["operator_image"][aperture] * agc * phase)
    np.testing.assert_allclose(action(aligned), signal, atol=2e-6, rtol=2e-5)
    return raw, aligned, observed, signal, noise, action


def simulate_block(packets, ids, receivers, scene_indices, causal, rf, policy, zero_context=False):
    return tuple(np.stack(column) for column in zip(*(
        simulate_packet(packet, row, rx, SCENES[scene], delay, *rf, policy, zero_context=zero_context)
        for packet, row, rx, scene, delay in zip(packets, ids, receivers, scene_indices, causal, strict=True)
    ), strict=True))


def fit_pairs(packets, ids, receivers, scenes, causal, rf, policy, release, zero_context=False):
    previous = sys.path[:]
    try:
        sys.path[:0] = [str(release), str(Path(release) / "code")]
        with ProcessPoolExecutor(max_workers=policy["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
            pieces = [pool.submit(simulate_block, packets[a:a + 16], ids[a:a + 16], receivers[a:a + 16],
                                  scenes[a:a + 16], causal[a:a + 16], rf, policy, zero_context)
                      for a in range(0, len(packets), 16)]
            columns = [future.result() for future in pieces]
    finally:
        sys.path[:] = previous
    names = ("clean", "reference", "observed", "signal", "noise")
    return {name: tensor(np.ascontiguousarray(np.concatenate(values)).view(np.float32)).view(torch.complex64)
            for name, values in zip(names, zip(*columns, strict=True), strict=True)}


def relative_error(prediction, reference, denominator=1.):
    return (power(prediction - reference) / denominator).mean()


def weighted_probe_gram(responses, basis_rms, precision):
    """Real normal-operator matrix on the canonical packet and synthetic probe."""
    spectra = torch.fft.fft(responses / basis_rms, norm="ortho")
    weighted = spectra * precision[:, None, :].sqrt()
    return (weighted.conj() @ weighted.transpose(-2, -1)).real / responses.shape[-1]


def normal_gram_error(estimated, target, basis_rms, precision):
    expected = weighted_probe_gram(target.detach(), basis_rms.detach(), precision.detach())
    actual = weighted_probe_gram(estimated, basis_rms.detach(), precision.detach())
    energy = expected.diagonal(dim1=-2, dim2=-1)
    scale = (energy.unsqueeze(-1) * energy.unsqueeze(-2)).clamp_min(.01)
    return ((actual - expected).square() / scale).mean()


def source_phase_cycles(reference, signal, causal, max_cycles):
    """Source-only reference frequency from a known simulated signal component."""
    n = reference.shape[-1]
    aligned = torch.where(causal[:, None], delay_wave(reference, 24), reference)
    correlation = aligned.conj() * signal
    prefix = torch.arange(n, device=reference.device)[None, :] < 24
    correlation = correlation.masked_fill(causal[:, None] & prefix, 0)
    frequencies = torch.fft.fftfreq(4 * n, device=reference.device) * n
    indices = torch.nonzero(frequencies.abs() <= max_cycles).flatten()
    spectrum = torch.fft.fft(correlation, n=4 * n).abs()
    return frequencies[indices[spectrum[:, indices].argmax(dim=-1)]]


def phase_cycles_from_rotation(rotation):
    adjacent = rotation[:, 1:] * rotation[:, :-1].conj()
    # Match the FFT target's cycles per N samples, including the last-to-first interval.
    return torch.angle(adjacent).mean(-1) * rotation.shape[-1] / (2 * math.pi)


def restoration_target(reference, causal, observation_frame):
    if observation_frame:
        return torch.where(causal[:, None], delay_wave(reference, 24), reference)
    return reference


def overlap_noise_error(estimate, noise, signal, *, complement=False):
    """Weight noise error toward occupied or complementary simulated-signal bins."""
    signal_power = torch.fft.fft(signal, dim=-1, norm="ortho").abs().square()
    weight = signal_power / (signal_power + signal_power.mean(-1, keepdim=True)).clamp_min(1e-12)
    if complement:
        weight = 1. - weight
    expected = torch.fft.fft(noise, dim=-1, norm="ortho")
    predicted = torch.fft.fft(estimate, dim=-1, norm="ortho")
    denominator = (weight * expected.abs().square()).sum(-1).clamp_min(1e-12)
    return ((weight * (predicted - expected).abs().square()).sum(-1) / denominator).mean()


def temporal_bilinear_error(estimate, reference):
    """Preserve short-lag complex products without fixing a global phase."""
    if estimate.shape != reference.shape or estimate.ndim != 2 or not estimate.is_complex():
        raise ValueError("Expected matched complex [batch,time] IQ")
    if estimate.shape[-1] <= 4:
        raise ValueError("Expected at least five IQ samples")
    terms = []
    for lag in (1, 4):
        predicted = estimate[:, lag:] * estimate[:, :-lag].conj()
        target = reference[:, lag:] * reference[:, :-lag].conj()
        numerator = (predicted - target).abs().square().mean(-1)
        denominator = target.abs().square().mean(-1).clamp_min(1e-12)
        terms.append((numerator / denominator).mean())
    return sum(terms) / len(terms)


def local_waveform_error(estimate, reference):
    """Relative complex error on fixed local blocks with a packet-power floor."""
    if estimate.shape != reference.shape or estimate.ndim != 2 or not estimate.is_complex():
        raise ValueError("Expected matched complex [batch,time] IQ")
    if estimate.shape[-1] % 128:
        raise ValueError("Expected a packet length divisible by 128")
    packet_power = reference.abs().square().mean(-1, keepdim=True).clamp_min(1e-12)
    errors = []
    for length in (32, 128):
        target = reference.unflatten(-1, (-1, length))
        delta = (estimate - reference).unflatten(-1, (-1, length))
        denominator = target.abs().square().mean(-1).clamp_min(packet_power * .1)
        errors.append((delta.abs().square().mean(-1) / denominator).mean())
    return sum(errors) / len(errors)


def local_spectral_error(estimate, reference):
    """Compare supported complex spectrum bins without weighting the strongest tones most."""
    if (estimate.shape != reference.shape or estimate.ndim != 2 or
            not estimate.is_complex() or not reference.is_complex() or estimate.shape[-1] < 128):
        raise ValueError("Expected aligned complex packets with at least 128 native IQ samples")

    def stft(wave, size, window):
        return torch.stft(wave, size, hop_length=size // 2, window=window, center=False,
                          normalized=True, onesided=False, return_complex=True)

    terms = []
    for size in (32, 128):
        window = torch.hann_window(size, dtype=estimate.real.dtype, device=estimate.device)
        with torch.no_grad():
            target = stft(reference, size, window)
            energy = target.abs().square()
            local_power = energy.mean(dim=-2, keepdim=True)
            packet_power = local_power.mean(dim=-1, keepdim=True)
            stabilizer = (.15 * local_power + .05 * packet_power).clamp_min(1e-8)
            support = energy / (energy + stabilizer)
            frequency_weight = support / (energy + stabilizer)
            content = (frequency_weight * energy).sum(dim=(-2, -1)).clamp_min(1.)
        error = (stft(estimate, size, window) - target).abs().square()
        terms.append(((frequency_weight * error).sum(dim=(-2, -1)) / content).mean())
    return sum(terms) / len(terms)


TEACHER_CONFIDENCE = .95


def clean_teacher_loss(reader, restored, clean_probabilities):
    """Match the source-only Clean distribution for confident packets."""
    target = clean_probabilities.repeat_interleave(2, dim=0)
    active = target.amax(-1) >= TEACHER_CONFIDENCE
    logits = reader(restored)
    if logits.shape != target.shape:
        raise ValueError("Restored teacher logits must match the cached source labels")
    cost = F.kl_div(logits.log_softmax(-1), target, reduction="none").sum(-1)
    return (cost * active.to(cost.dtype)).mean()


def receive_amplitude_loss(result, identity, signal, gain_limit):
    if (result.receive_amplitude is None or identity.receive_amplitude is None
            or result.signal_prediction is None or result.response_normalizer is None):
        raise ValueError("Receive amplitude supervision requires a normalized receive action")
    # Detach the shape response when deriving the scalar that fits the known simulated observation.
    shape = result.signal_prediction.detach() / result.receive_amplitude.detach()
    target = (rms(signal) / rms(shape)).clamp(1. / gain_limit, gain_limit)
    return (result.receive_amplitude.log() - target.log()).square().mean() + identity.receive_amplitude.log().square().mean()


def canonical_prior_error(result, reference):
    """Use the same legal source coordinate before either physical solve."""
    first, second = (stage.trajectory[1] for stage in result.stages)
    return (.25 * relative_error(result.coarse, reference)
            + .25 * relative_error(first, reference)
            + .50 * relative_error(second, reference))


def native_probe_rotation(clean, phase_aligned):
    """Map old probe inputs and old adjoints into the original source IQ gauge."""
    cross = (clean.conj() * phase_aligned).mean(-1, keepdim=True)
    magnitude = cross.abs()
    return torch.where(magnitude > 1e-8, cross.conj() / magnitude.clamp_min(1e-8), torch.ones_like(cross))


def applied_measurement_correction(stage):
    """Return the full disturbance removed from the original packet in this solve."""
    correction = stage.noise
    if stage.innovation_edit is not None:
        correction = correction + stage.joint_dose * stage.innovation_edit
    offset = getattr(stage, "observation_offset", None)
    return correction if offset is None else offset + correction


def first_measurement_error(stage, observed, peer, geometry):
    """Train the observation correction actually used by the joint solve."""
    scale = rms(observed.detach())
    error = ((observed - peer).detach() - applied_measurement_correction(stage)) / scale
    sample_error = power(error).mean()
    if geometry == "sample":
        return sample_error
    if geometry != "adjoint":
        raise ValueError("Unknown first-measurement geometry")
    equation = stage.equation
    action, precision = frozen_noise_projection(equation.action, equation.precision)
    projected_error = action.adjoint(apply_precision(error, precision))
    projected_input = action.adjoint(apply_precision(observed.detach() / scale, precision))
    # The normalization has no dependency on the independent source view.
    receive_error = (power(projected_error) / power(projected_input).clamp_min(.01)).mean()
    return .5 * (sample_error + receive_error)


def remaining_noise_error(stage, noiseless_observation):
    read = stage.post_correction
    if read is None:
        raise ValueError("Remaining noise supervision requires the captured post-correction observation")
    target = power(read.observation - noiseless_observation.detach()) / power(read.observation).clamp_min(1e-12)
    target = target.clamp(0., POST_CORRECTION_NOISE_LIMIT)
    return F.smooth_l1_loss((PHYSICAL_INVERSE_ANCHOR_RIDGE + read.noise_ratio).log(),
                            (PHYSICAL_INVERSE_ANCHOR_RIDGE + target).log())


def late_inverse_error(result, observed, noiseless, reference):
    """Fit the late solve action with its actual equation and a source-only noise-free measurement."""
    equation = result.stages[1].equation
    equation = equation._replace(state=equation.state.detach())
    scale = rms(observed.detach())
    source_measurement = noiseless.detach() / scale
    innovation = source_measurement - equation.action.apply(equation.state)
    source_rhs = equation.weight * equation.action.adjoint(apply_precision(innovation, equation.precision))
    source_rhs = (source_rhs + PHYSICAL_INVERSE_ANCHOR_RIDGE * equation.weight
                  * result.timing.advance(source_measurement) - equation.state + equation.prior_rhs.detach())
    restored = equation.solve(source_rhs) * scale
    target = reference.detach()
    return relative_error(restored, target, power(target).clamp_min(1e-5))


def source_probe_rotation(reference, signal, causal, cycles, delay):
    """Align the source phase ramp and its intercept to the exact probe coordinate."""
    length = reference.shape[-1]
    index = torch.arange(length, device=reference.device, dtype=cycles.dtype)
    radians = (index - (length - 1) / 2) * (2 * math.pi / length)
    phase = cycles[:, None] * radians
    unit = torch.polar(torch.ones_like(phase), phase)
    projected = reference * unit
    projected = torch.where(causal[:, None], delay_wave(projected, delay), projected)
    cross = (projected.conj() * signal).masked_fill(causal[:, None] & (index[None, :] < delay), 0.)
    offset = torch.angle(cross.mean(-1, keepdim=True))
    return unit * torch.polar(torch.ones_like(offset), offset)


def factorized_late_action_error(action, probe, forward_target, adjoint_target, causal, source_rotation):
    """Supervise the late FIR and amplitude in the source simulator's timing and phase coordinates."""
    channel = action.channel
    if channel.receive_amplitude is None or channel.response_normalizer is None:
        raise ValueError("Factorized supervision requires the normalized receive gain head")
    amplitude = channel.receive_amplitude / channel.response_normalizer.detach()
    timing = action.timing._replace(gate=causal[:, None].to(action.timing.gate))
    supervised = action._replace(channel=channel._replace(rotation=amplitude * source_rotation), timing=timing)
    forward = relative_error(supervised.apply(probe), forward_target, power(forward_target).clamp_min(1e-5))
    adjoint = relative_error(supervised.adjoint(probe), adjoint_target, power(adjoint_target).clamp_min(1e-5))
    return (forward + adjoint) / 2.


def objective(model, batch, weights, *, reader=None):
    observed, noise = batch["observed"].flatten(0, 1), batch["noise"].flatten(0, 1)
    reference, signal, causal = (batch[key].repeat_interleave(2, dim=0) for key in ("reference", "signal", "causal"))
    clean = batch["clean"]
    if model.config.get("raw_coordinate", False):
        # The same source packet's original Clean phase is the output coordinate.
        reference = clean.repeat_interleave(2, dim=0)
    probe_rotation = None
    if weights.get("probe_native_coordinate"):
        if not model.config.get("raw_coordinate", False) or not weights.get("operator_probe_forward"):
            raise ValueError("Native probe targets require original source coordinates and operator supervision")
        probe_rotation = native_probe_rotation(clean, batch["reference"])
    probe_options = {}
    if weights.get("operator_probe_forward"):
        probe = batch["action_probe"]
        if probe_rotation is not None:
            probe = probe_rotation * probe
        probe_options = dict(action_probe=probe.repeat_interleave(2, dim=0),
                             probe_adjoint=bool(weights.get("operator_probe_adjoint")))
        if probe_rotation is not None and probe_options["probe_adjoint"]:
            probe_options["adjoint_action_probe"] = batch["action_probe"].repeat_interleave(2, dim=0)
    if weights.get("operator_probe_solve"):
        probe_options["probe_observation"] = batch["probe_forward_target"].repeat_interleave(2, dim=0)
    noise_supervision = noise if weights.get("normal_equation_noise") else None
    direction_supervision = noise if weights.get("projected_noise_direction") else None
    dose_supervision = noise if weights.get("projected_noise_dose") else None
    source_signal = signal if weights.get("source_signal_solve") else None
    paired_gain = weights.get("gain_residual_space") == "paired_observation"
    calibrate_peer = paired_gain and weights["gain_residual_peer"]
    identity_gain_options = {}
    if weights.get("gain_residual"):
        if paired_gain:
            identity_gain_options.update(gain_residual_target=clean, gain_residual_space="paired_observation")
        if not paired_gain or calibrate_peer:
            # Reverse only the view axis. The peer shares the receive action but has independent noise.
            gain_target = batch["observed"].flip((1,)).flatten(0, 1) if calibrate_peer else signal
            probe_options.update(gain_residual_target=gain_target, gain_residual_space=weights["gain_residual_space"])
    supervise_solve = bool(weights.get("solve_direction"))
    if supervise_solve:
        probe_options["solve_direction_target"] = reference
    guide_relaxation = bool(weights.get("solve_relaxation_target"))
    if guide_relaxation:
        probe_options["solve_relaxation_target"] = restoration_target(
            reference, causal, model.config.get("observation_frame", False))
    calibrate_stability = bool(weights.get("joint_stability"))
    if calibrate_stability:
        probe_options["joint_stability_target"] = reference
    calibrate_dose = bool(weights.get("joint_dose_calibration"))
    if calibrate_dose:
        probe_options["joint_dose_reference"] = reference
    before_solve = bool(weights.get("canonical_prior"))
    early_reconstruction = bool(weights.get("early_reconstruction"))
    early_local = bool(weights.get("first_local_waveform"))
    early_spectral = bool(weights.get("first_local_spectrum"))
    measurement_loss = bool(weights.get("first_measurement"))
    remaining_noise_calibration = bool(weights.get("remaining_noise_calibration"))
    clean_joint_calibration = bool(weights.get("clean_joint_calibration"))
    measurement_geometry = weights.get("first_measurement_geometry")
    capture_measurement = measurement_loss and measurement_geometry == "adjoint"
    supervise_late_inverse = bool(weights.get("late_inverse"))
    supervise_factorized_action = bool(weights.get("late_factorized_action"))
    capture_joint = capture_measurement or supervise_late_inverse or supervise_factorized_action
    observed_frame = model.config.get("observation_frame", False)
    result = model._restore(observed, reference=reference,
                            capture=(before_solve or early_reconstruction or early_local or early_spectral
                                     or capture_joint or remaining_noise_calibration),
                            capture_joint=capture_joint,
                            noise_supervision=noise_supervision,
                            direction_supervision=direction_supervision, dose_supervision=dose_supervision,
                            source_signal=source_signal, detach_signal_prior=weights.get("source_signal_detach_prior", True),
                            **probe_options)
    clean_reference = clean if weights.get("clean_action") else None
    clean_probe_options = {}
    if clean_joint_calibration:
        clean_probe = batch["action_probe"].detach()
        clean_probe_options = dict(action_probe=clean_probe, probe_adjoint=True)
    identity = model._restore(clean, reference=clean_reference,
                              capture=(bool(weights.get("clean_trajectory")) or capture_measurement
                                       or remaining_noise_calibration),
                              capture_joint=capture_measurement,
                              solve_direction_target=clean if supervise_solve else None,
                              solve_relaxation_target=clean if guide_relaxation else None,
                              joint_stability_target=clean if calibrate_stability else None,
                              joint_dose_reference=clean if calibrate_dose else None,
                              **clean_probe_options, **identity_gain_options)
    reconstructed = result.restored.reshape_as(batch["observed"])
    target = restoration_target(reference, causal, observed_frame)
    timing = F.binary_cross_entropy_with_logits(result.timing_logit[:, 0], causal.float(), reduction="none")
    timing = (timing * torch.where(causal, weights.get("timing_positive_weight", 1.), 1.)).mean()
    costs = dict(
        reconstruction=relative_error(result.restored, target),
        stage_pair=relative_error(reconstructed[:, 0], reconstructed[:, 1]),
        clean_identity=relative_error(identity.restored, clean) + relative_error(identity.coarse, clean),
        timing=timing + F.binary_cross_entropy_with_logits(identity.timing_logit[:, 0], torch.zeros_like(clean.real[:, 0])),
    )
    if measurement_loss:
        measurement_target = weights.get("first_measurement_target", "peer")
        if measurement_target == "noiseless":
            target_observation = signal
        elif measurement_target == "peer":
            target_observation = batch["observed"].flip((1,)).flatten(0, 1)
        else:
            raise ValueError("Unknown first-measurement training target")
        costs["first_measurement"] = (
            first_measurement_error(result.stages[0], observed, target_observation, measurement_geometry)
            + first_measurement_error(identity.stages[0], clean, clean, measurement_geometry)
        )
    if weights.get("second_measurement"):
        costs["second_measurement"] = .5 * (
            first_measurement_error(result.stages[1], observed, signal, "sample")
            + first_measurement_error(identity.stages[1], clean, clean, "sample")
        )
    if supervise_late_inverse:
        costs["late_inverse"] = late_inverse_error(result, observed, signal, reference)
    if clean_joint_calibration:
        probe_power = power(clean_probe).clamp_min(1e-12)
        operator_error = .5 * (
            relative_error(identity.probe_forward, clean_probe, probe_power)
            + relative_error(identity.probe_adjoint, clean_probe, probe_power)
        )
        correction_error = first_measurement_error(identity.stages[1], clean, clean, "sample")
        costs["clean_joint_calibration"] = .5 * (operator_error + correction_error)
    if remaining_noise_calibration:
        errors = (remaining_noise_error(stage, noiseless)
                  for restoration, noiseless in ((result, signal), (identity, clean))
                  for stage in restoration.stages)
        costs["remaining_noise_calibration"] = sum(errors) / (len(result.stages) + len(identity.stages))
    if before_solve:
        costs["canonical_prior"] = canonical_prior_error(result, reference)
    if early_reconstruction or early_local or early_spectral:
        first = result.stages[0].trajectory[2]
        if observed_frame:
            first = result.timing.apply(first)
        if early_reconstruction:
            coarse = result.timing.apply(result.coarse) if observed_frame else result.coarse
            costs["early_reconstruction"] = .25 * relative_error(coarse, target) + .75 * relative_error(first, target)
        if early_local:
            costs["first_local_waveform"] = local_waveform_error(first, target)
        if early_spectral:
            costs["first_local_spectrum"] = local_spectral_error(first, target)
    if weights.get("context_signal"):
        costs["context_signal"] = .5 * (
            relative_error(result.context_signal, signal, power(observed).clamp_min(1e-5))
            + relative_error(identity.context_signal, clean)
        )
    if weights.get("temporal_bilinear"):
        costs["temporal_bilinear"] = (temporal_bilinear_error(result.restored, target) +
                                      temporal_bilinear_error(identity.restored, clean))
    if weights.get("local_waveform"):
        costs["local_waveform"] = (local_waveform_error(result.restored, target) +
                                   local_waveform_error(identity.restored, clean))
    if weights.get("normal_equation_noise"):
        costs["normal_equation_noise"] = result.normal_equation_noise_error
    if weights.get("projected_noise_direction"):
        costs["projected_noise_direction"] = result.projected_direction_error
    if weights.get("projected_noise_dose"):
        costs["projected_noise_dose"] = result.projected_dose_error
    if weights.get("clean_teacher"):
        if reader is None:
            raise ValueError("Teacher supervision requires the registered frozen source reader")
        costs["clean_teacher"] = clean_teacher_loss(reader, result.restored, batch["clean_teacher_probabilities"])
    if weights.get("clean_trajectory"):
        if weights.get("clean_trajectory_on_solved"):
            first = identity.stages[0].trajectory[2]
            if observed_frame:
                first = identity.timing.apply(first)
            # Preserve the first delivered Clean state and discourage a new edit on the second solve.
            costs["clean_trajectory"] = (relative_error(first, clean) + relative_error(identity.restored, first)) / 2
        else:
            costs["clean_trajectory"] = sum(relative_error(stage.trajectory[1], clean) for stage in identity.stages) / 2
    action_reads = (result,) if result.refined_action is None else (result, result.refined_action)
    if weights.get("phase_frequency") or supervise_factorized_action:
        target_cycles = source_phase_cycles(reference, signal, causal, model.config["phase_cycles"])
    if supervise_factorized_action:
        late_action = result.stages[1].equation.action
        rotation = source_probe_rotation(reference, signal, causal, target_cycles, late_action.timing.lag)
        costs["late_factorized_action"] = factorized_late_action_error(
            late_action, probe_options["action_probe"],
            batch["probe_forward_target"].repeat_interleave(2, dim=0),
            batch["probe_adjoint_target"].repeat_interleave(2, dim=0), causal, rotation)
    if weights.get("phase_frequency"):
        phase_scale = model.config["phase_cycles"]
        errors = [F.smooth_l1_loss(phase_cycles_from_rotation(item.phase_rotation) / phase_scale,
                                  target_cycles / phase_scale) for item in action_reads]
        costs["phase_frequency"] = sum(errors) / len(errors)
    if weights.get("global_phase_supervision"):
        if result.global_phase is None or not model.config.get("raw_coordinate", False):
            raise ValueError("Global phase supervision requires the raw source coordinate and a global phase head")
        target_phase = torch.angle((clean.conj() * batch["reference"]).mean(-1)).repeat_interleave(2)
        costs["global_phase_supervision"] = (1. - torch.cos(result.global_phase[:, 0] - target_phase)).mean()
    if result.signal_prediction is not None:
        power_input = power(observed).clamp_min(1e-5)
        errors = [relative_error(item.signal_prediction, signal, power_input) for item in action_reads]
        costs["action_fidelity"] = sum(errors) / len(errors)
    for name, field in (("forward", "probe_forward"), ("adjoint", "probe_adjoint")):
        if getattr(result, field) is not None:
            target = batch[f"probe_{name}_target"]
            if name == "adjoint" and probe_rotation is not None:
                target = probe_rotation * target
            target = target.repeat_interleave(2, dim=0)
            probe_power = power(target).clamp_min(1e-5)
            errors = [relative_error(getattr(item, field), target, probe_power) for item in action_reads]
            costs[f"operator_probe_{name}"] = sum(errors) / len(errors)
    if weights.get("operator_normal_gram"):
        target = torch.stack((signal, batch["probe_forward_target"].repeat_interleave(2, dim=0)), dim=1)
        basis_rms = torch.stack((rms(reference), rms(probe_options["action_probe"])), dim=1)
        normalized = observed / rms(observed)
        precision = observation_precision(normalized, **model.config["precision"])
        errors = [normal_gram_error(torch.stack((item.signal_prediction, item.probe_forward), dim=1),
                                    target, basis_rms, precision) for item in action_reads]
        costs["operator_normal_gram"] = sum(errors) / len(errors)
    if weights.get("operator_probe_solve"):
        probe = probe_options["action_probe"]
        costs["operator_probe_solve"] = relative_error(result.probe_solution, probe, power(probe).clamp_min(1e-5))
    if weights.get("source_signal_solve"):
        costs["source_signal_solve"] = relative_error(result.source_signal_solution, reference,
                                                      power(reference).clamp_min(1e-5))
    if weights.get("gain_residual"):
        if paired_gain:
            costs["gain_residual"] = identity.gain_residual_error
            if calibrate_peer:
                costs["gain_residual"] = costs["gain_residual"] + result.gain_residual_error
        else:
            costs["gain_residual"] = result.gain_residual_error
    if weights.get("precision_calibration"):
        costs["precision_calibration"] = result.precision_gain_error
    if supervise_solve:
        costs["solve_direction"] = (result.solve_direction_error + identity.solve_direction_error) / 2
    if guide_relaxation:
        costs["solve_relaxation_target"] = (result.solve_relaxation_error + identity.solve_relaxation_error) / 2
    if calibrate_stability:
        costs["joint_stability"] = (result.joint_stability_error + identity.joint_stability_error) / 2
    if calibrate_dose:
        costs["joint_dose_calibration"] = (result.joint_dose_error + identity.joint_dose_error) / 2
    if weights.get("band_precision"):
        mode = weights["band_precision_target"]
        if mode not in ("injected", "remaining"):
            raise ValueError("Unknown spectral reliability target")
        scale = rms(observed)
        targets = (noise, noise) if mode == "injected" else tuple(noise - stage.noise.detach() for stage in result.stages)
        errors = []
        for stage, clean_stage, target in zip(result.stages, identity.stages, targets, strict=True):
            predicted = stage.log_band_variance
            expected = relative_band_log_variance(target / scale, predicted.shape[-1])
            errors.extend((F.smooth_l1_loss(predicted, expected), clean_stage.log_band_variance.square().mean()))
        costs["band_precision"] = sum(errors) / len(errors)
    if clean_reference is not None:
        if identity.signal_prediction is None:
            raise ValueError("The clean action loss requires a receive action")
        identity_reads = (identity,) if identity.refined_action is None else (identity, identity.refined_action)
        clean_power = power(clean).clamp_min(1e-5)
        errors = [relative_error(item.signal_prediction, clean, clean_power) for item in identity_reads]
        costs["clean_action"] = sum(errors) / len(errors)
    if weights.get("receive_amplitude"):
        costs["receive_amplitude"] = receive_amplitude_loss(result, identity, signal, model.config.get("action_gain_limit"))
    if result.variance is not None:
        ratio = (power(noise) / power(observed).clamp_min(1e-5)).clamp(0., 1.)
        costs["variance"] = (result.variance.sqrt() - ratio.sqrt()).square().mean() + identity.variance.mean()
    if result.stages[0].noise is not None:
        denominator = power(observed).clamp_min(1e-5)
        # After a carried edit, compare the cumulative removal against the original noise.
        # Detach the offset so this loss teaches the incremental heads what remains.
        def cumulative(local, stage):
            return local if stage.observation_offset is None else local + stage.observation_offset.detach()

        noise_estimates = tuple(cumulative(stage.noise, stage) for stage in result.stages)
        directions = tuple(cumulative(stage.direction, stage) for stage in result.stages)
        costs["noise"] = sum(relative_error(estimate, noise, denominator) for estimate in noise_estimates) / 2
        costs["direction"] = sum(relative_error(estimate, noise, denominator) for estimate in directions) / 2
        costs["clean_noise"] = sum(power(cumulative(stage.noise, stage)).mean() for stage in identity.stages) / 2
        if weights.get("noise_dose"):
            scale = rms(observed)
            costs["noise_dose"] = sum(noise_dose_error(estimate / scale, noise / scale) for estimate in noise_estimates) / 2
        if weights.get("noise_overlap"):
            costs["noise_overlap"] = sum(overlap_noise_error(estimate, noise, signal) for estimate in noise_estimates) / 2
        if weights.get("noise_outside"):
            costs["noise_outside"] = sum(overlap_noise_error(estimate, noise, signal, complement=True)
                                         for estimate in noise_estimates) / 2
        if weights.get("noise_relative"):
            noise_power = power(noise).clamp_min(1e-8)
            costs["noise_relative"] = sum(relative_error(estimate, noise, noise_power) for estimate in noise_estimates) / 2
        if weights.get("noise_direction"):
            # Compare complex direction separately from magnitude, with a smooth origin.
            target_rms = power(noise).clamp_min(1e-12).sqrt()
            scores = []
            for estimate in noise_estimates:
                predicted_rms = (power(estimate) + 1e-4).sqrt()
                alignment = (estimate.conj() * noise).real.mean(-1, keepdim=True)
                scores.append((1. - alignment / (predicted_rms * target_rms)).mean())
            costs["noise_direction"] = sum(scores) / len(scores)

    return sum(weights[key] * cost for key, cost in costs.items()), costs


def route_timing_gradients(parameters, supervised, mode):
    """Preserve supervised timing gradients under competing restoration losses."""
    if mode not in ("timing_only", "project_conflict"):
        raise ValueError("Unknown timing gradient rule")
    pairs = [(p, g) for p, g in zip(parameters, supervised, strict=True) if g is not None]
    if not pairs or any(p.grad is None for p, _ in pairs):
        raise ValueError("Timing gradients must exist for the shared timing estimator")
    dot = sum((g * (p.grad - g)).sum() for p, g in pairs)
    norm = sum(g.square().sum() for _, g in pairs).clamp_min(1e-20)
    conflict = bool(dot.detach() < 0)
    correction = float((-dot / norm).clamp_min(0).detach())
    with torch.no_grad():
        for p, g in pairs:
            if mode == "timing_only":
                p.grad.copy_(g)
            elif conflict:
                p.grad.add_(g, alpha=correction)
    return conflict


def clip_and_route_timing(all_parameters, timing_parameters, supervised, mode, limit):
    """Keep the baseline global clip on other parameters, then cap the routed timing block."""
    total = torch.nn.utils.clip_grad_norm_(all_parameters, limit, error_if_nonfinite=True)
    coefficient = (limit / (total + 1e-6)).clamp(max=1.)
    auxiliary = [g * coefficient for g in supervised]
    timing_ids = {id(p) for p in timing_parameters}
    other_norm_sq = sum(p.grad.square().sum() for p in all_parameters
                        if id(p) not in timing_ids and p.grad is not None)
    if not torch.is_tensor(other_norm_sq):
        other_norm_sq = total.new_tensor(other_norm_sq)
    timing_limit = (total.new_tensor(limit).square() - other_norm_sq).clamp_min(0).sqrt()
    conflict = route_timing_gradients(timing_parameters, auxiliary, mode)
    routed_norm = torch.nn.utils.clip_grad_norm_(timing_parameters, timing_limit, error_if_nonfinite=True)
    return conflict, bool(routed_norm > timing_limit)


def fold_timing_normalization(linear, mean, std):
    with torch.no_grad():
        linear.weight.div_(std)
        linear.bias.sub_(linear.weight @ mean)


def pretrain_timing(net, data, device, steps):
    """Fit the existing timing head on same-side simulated timing and clean IQ."""
    captured = []
    hook = net.timing.net.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    features, targets = [], []
    try:
        with torch.no_grad():
            for start in range(0, len(data["clean"]), 64):
                stop = min(start + 64, len(data["clean"]))
                clean = data["clean"][start:stop].to(device)
                observed = data["observed"][start:stop].to(device)
                causal = data["causal"][start:stop].to(device, dtype=torch.float32)
                for wave, label in ((observed[:, 0], causal), (observed[:, 1], causal),
                                    (clean, torch.zeros_like(causal))):
                    net.timing(wave / rms(wave))
                    features.append(captured.pop())
                    targets.append(label)
    finally:
        hook.remove()
    x, labels = torch.cat(features), torch.cat(targets)
    if x.shape != (3 * len(data["clean"]), 12) or not torch.isfinite(x).all():
        raise ValueError("Invalid same-side source timing features")
    if not bool((labels == 0).any() and (labels == 1).any()):
        raise ValueError("Timing pretraining requires both simulated groups")
    mean, std = x.mean(0), x.std(0).clamp_min(1e-4)
    x = (x - mean) / std
    optimizer = torch.optim.Adam(net.timing.net.parameters(), lr=.01)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = net.timing.net(x).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=labels.new_tensor(2.))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite timing pretraining loss")
        loss.backward()
        optimizer.step()
        if step == 0 or step + 1 == steps:
            print("TIMING_PRETRAIN", step + 1, round(float(loss.detach()), 5), flush=True)
    fold_timing_normalization(net.timing.net[0], mean, std)
    return dict(timing_pretrain_steps=steps, timing_pretrain_physical_packets=len(data["clean"]),
                timing_pretrain_feature_rows=len(labels), timing_pretrain_feature_exposures=len(labels) * steps,
                timing_pretrain_positive_weight=2.)


def fit(arm, recipe, data, groups, microbatch, seed, *, reader=None):
    torch.manual_seed(seed)
    optimizer = recipe["optimizer"]
    stream_source = optimizer.get("stream_source", False)
    data_device = data["clean"].device
    device = torch.device("cuda") if stream_source else data_device
    if stream_source and data_device.type != "cpu":
        raise ValueError("Streaming requires CPU source tensors")
    net = ObservationGainRestorer(recipe["model"], arm).to(device)
    batch = optimizer["effective_batch"]
    count = len(data["clean"]) // groups
    if batch % microbatch or len(data["clean"]) != count * groups:
        raise ValueError("Unbalanced training data or inconsistent microbatch")
    started = time.monotonic()
    guided = bool(recipe["loss"].get("clean_teacher"))
    if guided != (reader is not None):
        raise ValueError("The frozen source reader must match the registered loss")
    teacher_evidence = {}
    teacher_active = None
    teacher_exposures = 0
    if guided:
        with torch.no_grad():
            probabilities = torch.cat([
                reader(rows.to(device)).softmax(-1).to(data_device)
                for rows in data["clean"].split(microbatch)
            ])
        if probabilities.ndim != 2 or probabilities.shape[0] != len(data["clean"]) or not bool(probabilities.isfinite().all()):
            raise FloatingPointError("Invalid source-U teacher probabilities")
        teacher_active = np.asarray((probabilities.amax(-1) >= TEACHER_CONFIDENCE).tolist(), dtype=bool)
        if not teacher_active.any():
            raise ValueError("No own-side source-U packet meets the registered confidence")
        data = dict(data, clean_teacher_probabilities=probabilities)
        teacher_evidence = dict(teacher_clean_forward_packets=len(probabilities),
                                teacher_qualified_source_packets=int(teacher_active.sum()),
                                teacher_cache_seconds=time.monotonic() - started)
    timing_pretrain_steps = optimizer.get("timing_pretrain_steps", 0)
    pretraining = pretrain_timing(net, data, device, timing_pretrain_steps) if timing_pretrain_steps else {}
    timing_rule = optimizer.get("timing_gradient_rule")
    if timing_rule == "frozen":
        if not timing_pretrain_steps:
            raise ValueError("Frozen timing requires the registered source pretraining")
        net.timing.requires_grad_(False)
    adam = torch.optim.AdamW(net.parameters(), lr=optimizer["learning_rate"], weight_decay=optimizer["weight_decay"])
    sampler = np.random.default_rng(recipe["sampling"]["batch_seed"])
    sampled = np.zeros(len(data["clean"]), dtype=bool)
    if timing_rule not in (None, "timing_only", "project_conflict", "frozen"):
        raise ValueError("Invalid timing gradient rule")
    routed = timing_rule in ("timing_only", "project_conflict")
    timing_params = tuple(net.timing.parameters()) if routed else ()
    all_params = tuple(net.parameters())
    timing_conflicts = 0
    timing_caps = 0
    for step in range(optimizer["steps"]):
        selected, _ = schedule_batch(sampler, groups, count, batch)
        sampled[selected] = True
        if guided:
            teacher_exposures += 2 * int(teacher_active[selected].sum())
        progress = step / max(1, optimizer["steps"] - 1)
        lo, hi = optimizer["min_learning_rate"], optimizer["learning_rate"]
        adam.param_groups[0]["lr"] = lo + .5 * (hi - lo) * (1. + math.cos(math.pi * progress))
        adam.zero_grad(set_to_none=True)
        totals = {}
        timing_aux = [torch.zeros_like(p) for p in timing_params]
        for rows in tensor(selected.astype(np.int64, copy=False), data_device).split(microbatch):
            batch_data = {key: value[rows] for key, value in data.items()}
            if stream_source:
                batch_data = {key: value.to(device) for key, value in batch_data.items()}
            total, costs = objective(net, batch_data, recipe["loss"], reader=reader)
            if routed:
                auxiliary = torch.autograd.grad(
                    costs["timing"] * recipe["loss"]["timing"] * microbatch / batch,
                    timing_params, retain_graph=True, allow_unused=True)
                for accumulator, gradient in zip(timing_aux, auxiliary, strict=True):
                    if gradient is not None:
                        accumulator.add_(gradient.detach())
            (total * microbatch / batch).backward()
            for key, value in costs.items():
                totals[key] = totals.get(key, 0.) + value.detach() * microbatch / batch
        if routed:
            conflict, capped = clip_and_route_timing(all_params, timing_params, timing_aux, timing_rule,
                                                     optimizer["gradient_clip"])
            timing_conflicts += int(conflict)
            timing_caps += int(capped)
        else:
            torch.nn.utils.clip_grad_norm_(all_params, optimizer["gradient_clip"], error_if_nonfinite=True)
        adam.step()
        if step == 0 or (step + 1) % 80 == 0 or step + 1 == optimizer["steps"]:
            print("SOURCE_FIT", arm, step + 1, {key: round(float(value), 5) for key, value in totals.items()},
                  flush=True)
    if guided:
        teacher_evidence.update(teacher_qualified_noisy_exposures=teacher_exposures,
                                teacher_qualified_distinct_packets=int((teacher_active & sampled).sum()),
                                teacher_restored_forward_packets=2 * batch * optimizer["steps"])
    return net.eval(), dict(steps=optimizer["steps"], physical_packets=int(sampled.sum()),
                            distinct_noisy_views=2 * int(sampled.sum()),
                            noisy_exposures=2 * batch * optimizer["steps"],
                            parameter_count=sum(parameter.numel() for parameter in net.parameters()),
                            elapsed_seconds=time.monotonic() - started,
                            timing_gradient_rule=timing_rule, timing_gradient_conflict_steps=timing_conflicts,
                            timing_gradient_capped_steps=timing_caps, stream_source=stream_source,
                            **pretraining, **teacher_evidence)
