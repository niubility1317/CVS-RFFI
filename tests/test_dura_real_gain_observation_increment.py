import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_frozen_time_frequency import FrozenTimeFrequencyIncrement, residual_consistency
from experiments.pamf_lora_main.dura_real_gain_observation_action import ActionRefinedIncrement, paired_observation_loss
from experiments.pamf_lora_main import dura_real_gain_observation_increment_run as run
from experiments.pamf_lora_main.dura_real_gain_observation_increment import ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_observation_retention import ProtectedObservationIncrement, stage_retention
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


class FixedPacket(nn.Module):
    def forward(self, received):
        return .91 * received, None


class FixedEstimator(nn.Module):
    def forward(self, received, coarse, *, variance_from_minimum):
        value = complex_iq(received)
        kernel = torch.zeros((len(received), 64), dtype=value.dtype, device=value.device)
        kernel[:, 0] = 1.
        gain = torch.ones_like(value) * (.82 + .02j)
        return Action(kernel, gain, .03 * gain.conj()), received.new_full((len(received),), .1)


class Parent(nn.Module):
    def __init__(self):
        super().__init__()
        self.packet = FixedPacket()
        self.physical = nn.Module()
        self.physical.coarse = nn.Conv1d(2, 2, 1)
        self.physical.estimator = FixedEstimator()
        self.physical.register_buffer('scale_exponent', torch.tensor(.5))
        self.physical.register_buffer('variance_from_minimum', torch.tensor(False))


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_increment_stages_start_at_the_original_native_baseline(anchor, width):
    torch.manual_seed(26)
    source = TrustedStageRecovery(Parent(), anchor)
    model = ObservationIncrement(source)
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = raw if width == 8192 else pair(raw)
    local, scale, observed, coarse, action, variance = source.observation(raw)
    center = complex_iq(coarse)
    baseline = local if width == 8192 else pair(scale * weighted_map(action, observed, center, variance,
                                                                      steps=2, initial=center))
    first, final, reported_anchor = model(native, readout=True)
    for stage in (first, final, reported_anchor):
        assert stage.shape == native.shape and stage.dtype == native.dtype
        torch.testing.assert_close(stage, baseline, atol=0, rtol=0)
    final.abs().square().mean().backward()
    assert all(p.temporal.out.bias.grad.abs().sum() > 0 for p in model.priors)
    assert all(p.grad is None and not p.requires_grad for key, p in model.named_parameters()
               if not key.startswith('priors.'))

    with torch.no_grad():
        model.priors[0].temporal.out.bias.fill_(.2)
        context, operator = model.observe(raw)
        online = model.refine(context, operator)
        cached = run.refine_cached(model, context)
        assert not torch.equal(online[1], online[2])
        for a, b in zip(online, cached, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_increment_worker_entrypoint_leaves_frozen_archive_import_available():
    subprocess.run((sys.executable, '-c',
                    f"import importlib,sys; importlib.import_module('{run.MODULE}'); "
                    "assert 'experiments.pamf_lora_main.dura_real_gain_fit' not in sys.modules"), check=True)


def test_missing_stage_blocks_truth_join():
    count = run.swap.COUNTS['wisig']
    whole = {f'{view}__{arm}': np.zeros(count, dtype=np.int16)
             for view in run.VIEWS['wisig'] for arm in run.ARMS}
    run.validate(whole, 'wisig')
    del whole['clean__observation_anchor']
    with pytest.raises(ValueError, match='before independent truth'):
        run.validate(whole, 'wisig')


def test_holdout_cross_entropy_serializes_three_finite_view_metrics():
    target = torch.tensor([[1., 0.], [0., 1.]])
    logits = torch.zeros(3, 2, 2)
    assert run.heldout_cross_entropy(target, logits) == pytest.approx([.69314718] * 3)
    grouped = run.heldout_cross_entropy(target.unflatten(0, (2, 1)), logits.unflatten(1, (2, 1)))
    np.testing.assert_allclose(grouped, np.full((3, 2), .69314718))


def test_raw_protection_starts_neutral_and_has_a_learning_gradient():
    torch.manual_seed(52)
    source = TrustedStageRecovery(Parent(), 'posterior')
    model = ProtectedObservationIncrement(source)
    signal = torch.randn(2, 256, dtype=torch.complex64)
    native = pair(signal)
    initial = model(native, readout=True)
    torch.testing.assert_close(initial[1], initial[2], atol=0., rtol=0.)
    (initial[1] - native).square().mean().backward()
    assert model.raw_mix[-1].bias.grad.abs().item() > 0
    with torch.no_grad():
        model.raw_mix[-1].bias.fill_(.5)
        updated = model(native)
        assert (updated - native).norm() < (initial[1] - native).norm()


def test_soft_margin_retention_penalizes_an_erased_stage_without_updating_anchor():
    soft = torch.tensor([[.95, .05], [.05, .95]])
    anchor = soft.log().repeat(3, 1, 1).requires_grad_()
    kept = torch.stack((anchor.detach(), anchor.detach())).requires_grad_()
    damaged = torch.stack((anchor.detach(), anchor.detach().flip(-1))).requires_grad_()
    good, bad = (stage_retention(x, soft, anchor) for x in (kept, damaged))
    assert bad > good
    bad.backward()
    assert anchor.grad is None
    assert damaged.grad.isfinite().all()


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_action_correction_is_neutral_and_can_learn_from_paired_observations(anchor, width):
    torch.manual_seed(74)
    source = TrustedStageRecovery(Parent(), anchor)
    model = ActionRefinedIncrement(source)
    model.priors.requires_grad_(False)
    raw = torch.randn(2, width, dtype=torch.complex64)
    context, original = model.observe(raw)
    refined = model.refine(context, original)
    prior_only = ObservationIncrement.refine(model, context, original)
    for output, baseline in zip(refined, prior_only, strict=True):
        torch.testing.assert_close(output, baseline, atol=0., rtol=0.)

    ((refined[1] - .7 * raw).abs().square().mean() + paired_observation_loss(model, context, .7 * raw)).backward()
    for head in (model.action_correction.point, model.action_correction.whole):
        assert head.bias.grad.isfinite().all() and head.bias.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.priors.parameters())
    with torch.no_grad():
        model.action_correction.point.bias.fill_(.5)
        changed = model.refine(context, original)[1]
        assert changed.shape == raw.shape and changed.dtype == raw.dtype
        assert changed.isfinite().all() and not torch.equal(changed, refined[1])


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_frozen_short_time_repair_has_a_neutral_origin_and_native_gradients(anchor, width):
    torch.manual_seed(128)
    source = TrustedStageRecovery(Parent(), anchor)
    model = FrozenTimeFrequencyIncrement(source)
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = raw if width == 8192 else pair(raw)
    with torch.no_grad():
        model.priors[0].temporal.out.bias.fill_(.1)
    context, operator = model.observe(raw)
    x = model.describe(context, operator)
    actual = model(native)
    torch.testing.assert_close(actual, x.parent if width == 8192 else pair(x.parent), atol=0., rtol=0.)
    corrected = model.correct(x)
    assert residual_consistency(x, corrected).item() == 0.
    (corrected - .8 * raw).abs().square().mean().backward()
    assert model.spectral[-1].bias.grad.abs().sum().item() > 0
    assert all(p.grad is None and not p.requires_grad for p in model.priors.parameters())
    with torch.no_grad():
        model.spectral[-1].bias[1] = .3
        edited = model(native)
        assert edited.shape == native.shape and edited.dtype == native.dtype
        assert edited.isfinite().all() and not torch.equal(edited, actual)
        fields = model.spectral_fields(x)
        torch.testing.assert_close(model.apply_spectral_edit(x, fields, (1,)), x.parent, atol=0, rtol=0)
        assert not torch.equal(model.apply_spectral_edit(x, fields, (3,)), x.parent)
        torch.testing.assert_close(model.apply_spectral_edit(x, fields), model.correct(x), atol=0, rtol=0)


def test_spectral_component_replay_requires_the_archived_full_decisions():
    from experiments.pamf_lora_main.dura_real_gain_spectral_components_run import require_replay

    replay = {'candidate': {'clean': np.array([1, 2], dtype=np.int16)},
              'increment_parent': {'clean': np.array([3, 2], dtype=np.int16)}}
    archive = {arm: {view: decision.copy() for view, decision in views.items()} for arm, views in replay.items()}
    require_replay(replay, archive)
    replay['candidate']['clean'][0] = 2
    with pytest.raises(ValueError, match='exact archived physical rows'):
        require_replay(replay, archive)


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_native_real_gain_prior_continues_from_current_state(anchor, width):
    from experiments.pamf_lora_main.dura_real_gain_continuation import ContinuationIncrement, rms

    torch.manual_seed(17)
    model = ContinuationIncrement(TrustedStageRecovery(Parent(), anchor))
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = raw if width == 8192 else pair(raw)
    observation, action = model.observe(raw)
    state = model.describe(observation, action)
    head = model.continuation[-1]

    initial = model(native)
    assert initial.shape == native.shape and initial.dtype == native.dtype
    torch.testing.assert_close(initial, state.parent if width == 8192 else pair(state.parent), atol=0., rtol=0.)
    (model.restore_cached(state) - .8 * raw).abs().square().mean().backward()
    assert head.bias.grad.isfinite().all() and head.bias.grad.abs().sum() > 0.
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in model.priors.parameters())
    with torch.no_grad():
        head.bias[:] = torch.tensor([.3, -.2, .1, .25, .04])
        prior, physical_step = model.proposal(state)
        actual = model.readout(state, action, (prior, physical_step))
        neutral = weighted_map(action, state.observed, state.state, state.variance, steps=2, initial=state.state)
        posterior = weighted_map(action, state.observed, prior, state.variance, steps=2, initial=state.state)
        edit = posterior - neutral + physical_step
        budget = (.025 + .40 * state.strength) * rms(state.state)
        reference = state.parent + state.scale * edit * (budget / rms(edit)).clamp_max(1.)
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=5e-6)
        assert not torch.equal(actual, state.parent)


def test_continuation_screen_rejects_a_missing_priority_view():
    from experiments.pamf_lora_main import dura_real_gain_continuation_run as continuation

    count = continuation.COUNTS['lora']
    predictions = {f'{view}__{arm}': np.zeros(count, dtype=np.int16)
                   for view in continuation.VIEWS['lora'] for arm in continuation.ARMS}
    settings = dict(counts=continuation.COUNTS, arm_names=continuation.ARMS, views=continuation.VIEWS)
    run.validate(predictions, 'lora', **settings)
    del predictions['practical_mid_urban__candidate']
    with pytest.raises(ValueError, match='before independent truth'):
        run.validate(predictions, 'lora', **settings)


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_fresh_dura_priors_are_neutral_and_learn_at_both_native_lengths(anchor, width):
    from experiments.pamf_lora_main.dura_real_gain_source_dual_stage import SourceDualStage

    torch.manual_seed(40)
    model = SourceDualStage(TrustedStageRecovery(Parent(), anchor))
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = raw if width == 8192 else pair(raw)
    context, action = model.observe(raw)
    for wave in model(native, readout=True):
        expected = context.anchor if width == 8192 else pair(context.anchor)
        torch.testing.assert_close(wave, expected, atol=0, rtol=0)
    first, final, _ = model.refine(context, action)
    ((first - raw).abs().square().mean() + (final - raw).abs().square().mean()).backward()
    for prior in model.priors:
        for head in (prior.temporal.out, prior.gain[-1]):
            assert head.bias.grad.isfinite().all() and head.bias.grad.abs().sum() > 0.
    with torch.no_grad():
        model.priors[0].gain[-1].bias[1] = .2
        model.priors[1].temporal.out.bias[0] = .2
        model.priors[1].log_noise_scale.fill_(1.)
        changed = model.refine(context, action)[1]
        assert changed.dtype == raw.dtype and changed.shape == raw.shape and changed.isfinite().all()
        assert not torch.equal(changed, model.refine(context, action, spectral=False)[1])
        assert not torch.equal(changed, model.refine(context, action, calibrate_variance=False)[1])


def test_difficult_pair_training_penalizes_the_worse_registered_view():
    from experiments.pamf_lora_main.dura_real_gain_source_dual_stage import difficult_pair_loss

    target = torch.tensor([[.98, .02]])
    correct = target.log().repeat(2, 3, 1, 1)
    worse = correct.clone()
    worse[1, 0] = worse[1, 0].flip(-1)
    assert difficult_pair_loss(worse, target, correct[0]) > difficult_pair_loss(correct, target, correct[0])
    torch.testing.assert_close(difficult_pair_loss(worse, target, correct[0]),
                               difficult_pair_loss(worse[:, [1, 0, 2]], target, correct[0]))


def test_waveform_only_pair_cache_does_not_read_classifier_logits(monkeypatch):
    from experiments.pamf_lora_main import dura_real_gain_terminal_blend_run as pairs
    from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as coverage
    from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage_run as coverage_run

    proof = dict(source_U=3, source_per_session=3, source_sessions=1)
    monkeypatch.setattr(coverage_run, 'expected', lambda dataset: proof)
    monkeypatch.setattr(pairs, 'read', lambda path: proof)
    example = torch.ones(3, 256, dtype=torch.complex64)
    data = dict(physical_u_rows=torch.arange(3), source_group_rows=torch.zeros(3, dtype=torch.int64),
                namespace=coverage.NAMESPACE, left=example, right=example, clean=example)
    def load(path, *, mmap, **kwargs):
        assert isinstance(path, str) and mmap
        return data

    monkeypatch.setattr(pairs.torch, 'load', load)
    views, logits, fit_rows, held = pairs.source_pairs(
        dict(project='.'), 'wisig', np.arange(3), None, 'cpu', np.random.default_rng(7), per_group=3, reserve=1)
    assert logits is None and all(view.shape == (3, 256) for view in views)
    assert fit_rows.tolist() == [[0, 1]] and held.tolist() == [2]


def test_waveform_trajectory_loss_penalizes_phase_and_keeps_two_gradients():
    from experiments.pamf_lora_main.dura_real_gain_waveform_trajectory import waveform_trajectory_loss

    rng = torch.Generator().manual_seed(11)
    clean = torch.randn(2, 256, dtype=torch.complex64, generator=rng)
    anchor = clean.unsqueeze(0).repeat(3, 1, 1)
    guide = anchor[:2].unsqueeze(0).repeat(2, 1, 1, 1)
    reference = anchor.unsqueeze(0).repeat(2, 1, 1, 1)
    changed = (1j * reference).requires_grad_()
    loss = waveform_trajectory_loss(changed, guide, clean, anchor)
    assert loss > waveform_trajectory_loss(reference, guide, clean, anchor)
    grad, = torch.autograd.grad(loss, changed)
    assert grad.isfinite().all() and (grad.abs().sum(dim=(1, 2, 3)) > 0.).all()


@pytest.mark.parametrize('width', [256, 8192])
def test_relative_source_reference_aligns_rotations_without_using_output(width):
    from experiments.pamf_lora_main.dura_real_gain_local_phase import aligned_source_error, split_tiles

    torch.manual_seed(width)
    clean = torch.randn(2, width, dtype=torch.complex64)
    angles = torch.linspace(-2., 2., 8)[None, :, None]
    rotated = (split_tiles(clean) * torch.exp(1j * angles)).flatten(-2)
    anchor = torch.stack((rotated, rotated * 1j, clean))
    error = aligned_source_error(anchor, clean, anchor)
    torch.testing.assert_close(error, torch.zeros_like(error), atol=1e-12, rtol=0)
    distance = aligned_source_error(anchor * 1j, clean, anchor)
    assert (distance > 1.).all()


def test_local_phase_projection_respects_each_tile_and_silent_reference():
    from experiments.pamf_lora_main.dura_real_gain_local_phase import LOCAL_EDIT_LIMIT, project_local_edit, split_tiles

    torch.manual_seed(54)
    anchor = torch.randn(2, 256, dtype=torch.complex64)
    anchor[:, :32] = 0.
    proposed = torch.randn_like(anchor) + 1j * anchor
    bounded = project_local_edit(proposed, anchor, preserve_phase=True)
    after = split_tiles(anchor + bounded)
    base = split_tiles(anchor)
    inner = (after * base.conj()).sum(-1)
    assert inner.imag.abs().max() < 2e-5 and (inner.real >= 0.).all()
    assert (split_tiles(bounded).norm(dim=-1) <= LOCAL_EDIT_LIMIT * base.norm(dim=-1) + 1e-6).all()
    torch.testing.assert_close(bounded[:, :32], torch.zeros_like(bounded[:, :32]), atol=0., rtol=0.)


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_local_phase_zero_keeps_frozen_native_parent_and_new_grads(anchor, width):
    from experiments.pamf_lora_main.dura_real_gain_local_phase import LocalPhaseStages

    torch.manual_seed(81)
    short = TrustedStageRecovery(Parent(), anchor)
    parent = ObservationIncrement(short)
    with torch.no_grad():
        parent.priors[0].temporal.out.bias[:] = .25
    model = LocalPhaseStages(short, parent)
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = raw if width == 8192 else pair(raw)
    first, final, frozen = model(native, readout=True)
    torch.testing.assert_close(final, parent(native), atol=2e-6, rtol=0.)
    torch.testing.assert_close(first, frozen, atol=2e-6, rtol=0.)
    ((first - native).abs().square().mean() + (final - native).abs().square().mean()).backward()
    assert all(p.grad is None and not p.requires_grad for p in parent.parameters())
    assert all(p.temporal.out.bias.grad.isfinite().all() and p.temporal.out.bias.grad.abs().sum() > 0
               for p in model.priors)


def test_frequency_weight_is_part_of_the_observation_normal_equation():
    from experiments.pamf_action_restore.models import SCALE
    from experiments.pamf_lora_main.dura_real_gain_colored_evidence import evidence_cg

    class Identity:
        def __call__(self, wave):
            return wave

        adjoint = __call__

    torch.manual_seed(90)
    error, shift = torch.randn(2, 2, 256, dtype=torch.complex64)
    anchor = torch.randn_like(error)
    noise = torch.full((2, 1), .03)
    action = Identity()
    unit = evidence_cg(action, error, shift, noise)
    original = weighted_map(action, anchor + error, anchor + shift, noise, steps=2, initial=anchor)
    torch.testing.assert_close(anchor + unit, original, atol=2e-6, rtol=0.)

    multiplier = torch.tensor([.5, 1.5]).repeat_interleave(128).expand(2, -1)
    precision = multiplier / noise
    estimate = evidence_cg(action, error, shift, noise, multiplier - 1.)
    expected = torch.fft.ifft((precision * torch.fft.fft(error) + torch.fft.fft(shift) / SCALE**2)
                              / (precision + 1. / SCALE**2))
    torch.testing.assert_close(estimate, expected, atol=2e-6, rtol=0.)
    assert not torch.equal(estimate, unit)


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_colored_evidence_preserves_native_anchor_and_learns_both_channels(anchor, width):
    from experiments.pamf_lora_main.dura_real_gain_colored_evidence import ColoredEvidenceRecovery

    torch.manual_seed(63)
    short = TrustedStageRecovery(Parent(), anchor)
    model = ColoredEvidenceRecovery(short)
    with torch.no_grad():
        model.priors[0].temporal.out.bias.fill_(.2)
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = raw if width == 8192 else pair(raw)
    context, action = model.observe(raw)
    expected = context.anchor if width == 8192 else pair(context.anchor)
    assert model(native).shape == native.shape and model(native).dtype == native.dtype
    torch.testing.assert_close(model(native), expected, atol=2e-6, rtol=0.)
    for variant in model.solutions(context, action, include_color_only=True):
        torch.testing.assert_close(variant, context.anchor, atol=2e-6, rtol=0.)
    (_, estimate, _) = model.refine(context, action)
    loss = (estimate - .8 * raw).abs().square().mean()
    loss.backward()
    grad = model.evidence[-1].weight.grad.flatten(1)
    assert grad.isfinite().all() and (grad.abs().sum(-1) > 0.).all()
    assert all(p.grad is None and not p.requires_grad for p in model.priors.parameters())


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_joint_trajectory_preserves_a_protected_packet_and_trains_all_stages(anchor, width):
    from experiments.pamf_lora_main.dura_real_gain_joint_trajectory import JointTrajectoryDura

    class FitEstimator(FixedEstimator):
        def __init__(self):
            super().__init__()
            self.shift = nn.Parameter(torch.zeros(()))

        def forward(self, received, coarse, *, variance_from_minimum):
            action, variance = super().forward(received, coarse, variance_from_minimum=variance_from_minimum)
            return action, variance * self.shift.exp()

    torch.manual_seed(23)
    parent = Parent()
    parent.physical.estimator = FitEstimator()
    parent.physical.priors = nn.ModuleList(nn.Conv1d(9, 2, 1) for _ in range(3))
    source = TrustedStageRecovery(parent, anchor)
    model = JointTrajectoryDura(source)
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = pair(raw) if width == 256 else raw
    outputs = model(native, readout=True)
    assert len(outputs) == 5
    for wave in outputs:
        assert wave.shape == native.shape and wave.dtype == native.dtype and torch.isfinite(wave).all()
    torch.testing.assert_close(outputs[1], outputs[2], rtol=0, atol=0)

    context, ref = model.observe(raw)
    ref = ref._replace(strength=torch.ones_like(ref.strength))
    first, final, _ = model.stages(context, ref)
    no_gain = model.stages(context, ref, use_gain=False)[1]
    assert not torch.equal(no_gain, final)
    (first.abs().square().mean() + final.abs().square().mean()).backward()
    fitted = (model.coarse.weight, model.estimator.shift,
              *(prior.weight for prior in model.priors), model.gain.net[-1].bias)
    assert all(value.grad is not None and value.grad.isfinite().all() and value.grad.abs().sum() > 0 for value in fitted)
    assert all(x.grad is None and not x.requires_grad for x in model.source.parameters())


def test_joint_trajectory_rejects_missing_low_suburban_readout():
    from experiments.pamf_lora_main import dura_real_gain_joint_trajectory_run as next_run

    values = {f'{view}__{arm}': np.zeros(next_run.COUNTS['wisig'], dtype=np.int16)
              for view in next_run.VIEWS['wisig'] for arm in next_run.ARMS}
    next_run.core.validate(values, 'wisig', counts=next_run.COUNTS, arm_names=next_run.ARMS, views=next_run.VIEWS)
    del values['practical_low_suburban__candidate']
    with pytest.raises(ValueError, match='before independent truth'):
        next_run.core.validate(values, 'wisig', counts=next_run.COUNTS, arm_names=next_run.ARMS, views=next_run.VIEWS)


def test_joint_worker_preserves_the_archived_source_module_import():
    from experiments.pamf_lora_main import dura_real_gain_joint_trajectory_run as next_run

    subprocess.run((sys.executable, '-c',
                    f"import importlib,sys; importlib.import_module('{next_run.MODULE}'); "
                    "assert 'experiments.pamf_lora_main.dura_real_gain_fit' not in sys.modules"), check=True)


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_gain_transport_trace_replays_native_parent_and_matches_candidate_entry(anchor, width):
    from experiments.pamf_lora_main.dura_real_gain_joint_trajectory import JointTrajectoryDura
    from experiments.pamf_lora_main.dura_real_gain_transport_run import trace_native

    torch.manual_seed(63)
    parent = Parent()
    parent.physical.priors = nn.ModuleList(nn.Conv1d(9, 2, 1) for _ in range(3))
    source = TrustedStageRecovery(parent, anchor)
    source.clean_limit.fill_(-1.)
    model = JointTrajectoryDura(source)
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = pair(raw) if width == 256 else raw
    with torch.no_grad():
        values, metrics = trace_native(model, native)
        parent_outputs = model(native, readout=True)
        assert metrics.shape == (len(native), 2, 9) and torch.isfinite(metrics).all()
        torch.testing.assert_close(values[1], parent_outputs[1], rtol=0., atol=0.)
        torch.testing.assert_close(values[2], parent_outputs[3], rtol=0., atol=0.)
        torch.testing.assert_close(values[0], trace_native(model, native, diagnostic=False), rtol=0., atol=0.)
        assert all(value.shape == native.shape and value.dtype == native.dtype for value in values)
    with pytest.raises(ValueError, match='Expected native'):
        trace_native(model, raw.real)


def test_gain_transport_retention_matches_scalar_forward_model():
    from experiments.pamf_action_restore.models import SCALE
    from experiments.pamf_lora_main.dura_real_gain_transport import METRICS, measure, restore_missing_gain
    from experiments.pamf_r65_inference.program import reused_map

    torch.manual_seed(29)
    base = torch.randn(2, 256, dtype=torch.complex64)
    alternative = 1.03 * base
    action, _ = FixedEstimator()(pair(base), pair(base), variance_from_minimum=False)
    # The identity observation has exact scalar posterior shrinkage.
    action = Action(action.kernel, torch.ones_like(action.main), torch.zeros_like(action.image))
    variance = torch.full((2, 1), 1.e-4)
    observed = .4 * base
    adjoint = observed - base
    before = reused_map(action, base, base, variance, adjoint)
    after = reused_map(action, alternative, base, variance, adjoint)
    values = measure(torch.full_like(base.real, .5), variance, alternative, base, after, before, base,
                     action, torch.ones_like(variance))
    expected = (variance / (variance + SCALE**2)).flatten()
    for name in ('observed_retention', 'directional_map_retention'):
        torch.testing.assert_close(values[:, METRICS.index(name)], expected, atol=1e-5, rtol=0.)
    corrected = restore_missing_gain(base, alternative, before, after)
    current = torch.fft.fft(after)
    new = torch.fft.fft(corrected)
    phase = new * current.conj()
    assert phase.real.min() > 0
    torch.testing.assert_close(phase.imag, torch.zeros_like(phase.imag), atol=1e-4, rtol=0.)


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_relative_map_is_neutral_at_initialization_with_both_trainable_directions(anchor, width):
    from experiments.pamf_lora_main.dura_real_gain_relative_map import RelativeMapRecovery

    torch.manual_seed(117)
    parent = Parent()
    parent.physical.priors = nn.ModuleList(nn.Conv1d(9, 2, 1) for _ in range(3))
    model = RelativeMapRecovery(TrustedStageRecovery(parent, anchor))
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = pair(raw) if width == 256 else raw
    context, action = model.observe(raw)
    expected = pair(context.anchor) if width == 256 else context.anchor
    for output in model(native, readout=True):
        assert output.shape == native.shape and output.dtype == native.dtype
        torch.testing.assert_close(output, expected, rtol=0., atol=0.)
    context = context._replace(strength=torch.ones_like(context.strength))
    (first, final, _), evidence = model.refine(context, action, profile=True)
    assert evidence.shape == (2, 2, 6) and torch.isfinite(evidence).all()
    (first.abs().square().mean() + final.abs().square().mean()).backward()
    probes = [prior.temporal.out.bias for prior in model.priors]
    probes.extend(prior.spectral.gain[-1].bias for prior in model.priors)
    assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in probes)
    assert all(p.grad is None and not p.requires_grad for p in model.source.parameters())


def test_relative_map_is_independent_of_action_amplitude_units():
    from experiments.pamf_lora_main.dura_real_gain_relative_map import action_power, solve_edit

    torch.manual_seed(116)
    anchor = torch.randn(2, 256, dtype=torch.complex64)
    proposal = .12 * torch.randn_like(anchor)
    kernel = torch.zeros((2, 64), dtype=anchor.dtype)
    kernel[:, 0] = 1.
    main = torch.ones_like(anchor) * (1.1 + .1j)
    identity = Action(kernel, main, torch.zeros_like(main))
    invariance = []
    for factor in (.03, 1., 125.):
        action = Action(identity.kernel, factor * identity.main, factor * identity.image)
        power = action_power(action, anchor, action(anchor))
        solution = solve_edit(action, proposal, power)
        torch.testing.assert_close(solution, .5 * proposal, rtol=0., atol=2.e-6)
        invariance.append(solution)
    for result in invariance[1:]:
        torch.testing.assert_close(result, invariance[0], rtol=0., atol=3.e-6)

    varying = main * (1. + .4 * torch.arange(256).float().sin())
    action = Action(kernel, varying, .3 * varying.conj())
    shifted = Action(kernel, 70. * varying, 70. * .3 * varying.conj())
    sides = [solve_edit(a, proposal, action_power(a, anchor, a(anchor))) for a in (action, shifted)]
    torch.testing.assert_close(sides[0], sides[1], rtol=0., atol=2.e-6)


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_observed_residual_reaches_the_solve_and_can_be_disabled_exactly(anchor, width):
    from experiments.pamf_lora_main.dura_real_gain_observed_residual import ObservedResidualRecovery
    from experiments.pamf_lora_main.dura_real_gain_relative_map import RelativeMapRecovery

    torch.manual_seed(78)
    parent = Parent()
    parent.physical.priors = nn.ModuleList(nn.Conv1d(9, 2, 1) for _ in range(3))
    source = TrustedStageRecovery(parent, anchor)
    source.clean_limit.fill_(-1.)
    model = ObservedResidualRecovery(source)
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = pair(raw) if width == 256 else raw
    context, action = model.observe(raw)
    expected = pair(context.anchor) if width == 256 else context.anchor
    for output in model(native, readout=True):
        assert output.shape == native.shape and output.dtype == native.dtype
        torch.testing.assert_close(output, expected, atol=0., rtol=0.)

    (first, final, _), profile = model.refine(context, action, profile=True)
    assert profile.shape == (2, 2, 8) and torch.isfinite(profile).all()
    (first.abs().square().mean() + final.abs().square().mean()).backward()
    for head in model.measurement_gain:
        grad = head.gain[-1].bias.grad
        assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0

    reference = RelativeMapRecovery(source)
    with torch.no_grad():
        model.measurement_gain[0].gain[-1].bias.fill_(.4)
        model.priors[-1].spectral.gain[-1].bias.fill_(.13)
        reference.priors.load_state_dict(model.priors.state_dict())
        for a, b in zip(model.refine(context, action, observation_term=False),
                        reference.refine(context, action), strict=True):
            torch.testing.assert_close(a, b, atol=0., rtol=0.)
        assert not torch.equal(model.refine(context, action)[1], reference.refine(context, action)[1])


def test_observed_residual_evidence_keeps_its_normalized_magnitude_under_action_rescaling():
    from experiments.pamf_lora_main.dura_real_gain_observed_residual import normalized_evidence
    from experiments.pamf_lora_main.dura_real_gain_relative_map import PositiveSpectralEdit, action_power

    torch.manual_seed(79)
    anchor, observed = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    action, _ = FixedEstimator()(pair(anchor), pair(anchor), variance_from_minimum=False)
    gain = PositiveSpectralEdit()
    with torch.no_grad():
        gain.gain[-1].bias.fill_(.25)
        proposals = []
        for multiplier in (.2, 1., 60.):
            scaled = Action(action.kernel, multiplier * action.main, multiplier * action.image)
            modeled = scaled(anchor)
            measurement = multiplier * observed
            proposals.append(normalized_evidence(gain, scaled, measurement, modeled, measurement-modeled,
                action_power(scaled, anchor, modeled), torch.ones((2, 1))))
        for other in proposals[1:]:
            torch.testing.assert_close(other, proposals[0], atol=2.e-6, rtol=0.)
