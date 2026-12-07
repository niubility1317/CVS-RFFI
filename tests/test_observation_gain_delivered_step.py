import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main import observation_gain_delivered_step as delivery
from test_observation_gain_joint_dose import config


def test_output_controls_match_amplitude_or_reflect_only_the_real_raw_axis():
    first = torch.tensor([[.4 + .1j, -.1 + .4j, .8 + .5j]], dtype=torch.complex64)
    learned_step = torch.tensor([[.1 - .2j, -.3 + .2j, .12j]])
    quarter_step = torch.tensor([[.15 + .27j, .8 - .3j, -.4j]])
    received = first + torch.tensor([[.2j, -.1 + .07j, .7 - .1j]])
    waves, stats = delivery.step_controls(first, first + learned_step, first + quarter_step, received)
    half, learned_direction, quarter_direction, raw_direction, reflected = (wave - first for wave in waves)
    magnitude = lambda d: torch.linalg.vector_norm(d, dim=-1)
    inner = lambda a, b: (a.conj() * b).real.sum(-1)
    toward = received - first
    torch.testing.assert_close(half, .5 * learned_step)
    torch.testing.assert_close(magnitude(learned_direction), magnitude(quarter_step))
    torch.testing.assert_close(magnitude(quarter_direction), magnitude(learned_step))
    torch.testing.assert_close(magnitude(raw_direction), magnitude(quarter_step))
    torch.testing.assert_close(magnitude(reflected), magnitude(quarter_step))
    torch.testing.assert_close(inner(reflected, toward), -inner(quarter_step, toward))
    torch.testing.assert_close(inner(raw_direction, toward), magnitude(quarter_step) * magnitude(toward))
    assert stats["raw_direction_nonzero_dose_count"] == [True]


def test_unresolved_direction_uses_existing_step_and_is_finite_when_packet_is_zero():
    first = torch.zeros(2, 256, dtype=torch.complex64)
    quarter = first.clone()
    quarter[0, :10] = .1j
    waves, stats = delivery.step_controls(first, first, quarter, first)
    _, learned_direction, _, raw_direction, reflected = waves
    for wave in (learned_direction, raw_direction, reflected):
        torch.testing.assert_close(wave, quarter)
    assert stats["learned_direction_nonzero_dose_count"] == [False, False]
    assert stats["raw_direction_nonzero_dose_count"] == [False, False]
    assert all(torch.isfinite(torch.as_tensor(value)).all() for value in stats.values())


@pytest.mark.parametrize("length", [256, 8192])
@torch.no_grad()
def test_controls_preserve_frozen_anchors_in_observed_coordinates(length):
    torch.manual_seed(160)
    cfg = config(source.JOINT_DOSE_RUN, "dose_source_calibrated")["model"]
    model = gain.ObservationGainRestorer(cfg).eval()
    model.stage.prior.bias.fill_(.25)
    raw = .027 * torch.randn(2, length, dtype=torch.complex64)
    waves, stats = delivery.readouts(model, raw, None, None)
    paths = dict(zip(delivery.MODES, waves, strict=True))
    base = model._restore(raw, capture=True)
    quarter = model._restore(raw, fixed_joint_dose=(None, .25)).restored
    torch.testing.assert_close(paths["stage_one"], base.timing.apply(base.stages[0].trajectory[2]), atol=0, rtol=0)
    torch.testing.assert_close(paths["learned"], model(raw), atol=0, rtol=0)
    torch.testing.assert_close(paths["quarter_second"], quarter, atol=0, rtol=0)
    assert all(wave.shape == raw.shape for wave in waves)
    assert all(len(value) == len(raw) for value in stats.values())
