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
