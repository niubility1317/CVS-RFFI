import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source, stage_action_components, stage_action_probe
from experiments.pamf_lora_main.observation_gain_action_components import oracle_batch
from experiments.pamf_lora_main.physical_inverse import ReplayAction
from test_observation_gain_joint_dose import config
from test_physical_inverse_inputs import ScalarReceiveAction


@pytest.mark.parametrize("length", [256, 8192])
@torch.no_grad()
def test_each_solve_override_changes_only_its_selected_action(length):
    torch.manual_seed(183)
    model = gain.ObservationGainRestorer(config(source.CARRIED_NOISELESS_RUN, "carried_noiseless")["model"]).eval()
    model.stage.prior.bias.fill_(.12)
    model.stage.direction.bias.fill_(.10)
    model.stage.innovation_gain.net[-1].bias.fill_(.24)
    action = ScalarReceiveAction(.59 + .25j)
    signal = action.apply(.7 * torch.randn(2, length, dtype=torch.complex64))
    raw = signal + .2 * torch.randn_like(signal)
    args = dict(known_noise=(raw - signal, torch.zeros_like(raw)), capture=True, capture_joint=True)
    none = model._restore(raw, **args)
    first = model._restore(raw, known_solve_action=(action, None), **args)
    second = model._restore(raw, known_solve_action=(None, action), **args)
    both = model._restore(raw, known_solve_action=(action, action), **args)

    assert first.stages[0].equation.action is action and first.stages[1].equation.action is not action
    assert second.stages[1].equation.action is action and second.stages[0].equation.action is not action
    torch.testing.assert_close(none.stages[0].trajectory[2], second.stages[0].trajectory[2], rtol=0, atol=0)
    torch.testing.assert_close(first.stages[0].trajectory[2], both.stages[0].trajectory[2], rtol=0, atol=0)
    torch.testing.assert_close(both.restored, model._restore(raw, known_solve_action=action, **args).restored)
    assert not torch.equal(first.restored, second.restored)
    for row in (none, first, second, both):
        start = raw - row.stages[0].noise
        end = raw - row.stages[1].observation_offset - row.stages[1].noise
        torch.testing.assert_close(start, signal)
        torch.testing.assert_close(end, signal)
    waves, metrics = stage_action_probe.readouts(model, raw, signal, action)
    mapped = dict(zip(stage_action_probe.MODES, waves, strict=True))
    torch.testing.assert_close(mapped["learned"], model(raw), rtol=0., atol=0.)
    torch.testing.assert_close(mapped["exact_second"], second.restored, rtol=0., atol=0.)
    torch.testing.assert_close(mapped["exact_both"], both.restored, rtol=0., atol=0.)
    assert max(metrics["exact_both_stage2_measurement_error_ratio"]) < 1e-6

@pytest.mark.parametrize("length", [256, 8192])
@torch.no_grad()
def test_late_component_removal_preserves_the_frozen_measurement_and_witness(length):
    import numpy as np
    from scipy.sparse import eye

    torch.manual_seed(188)
    model = gain.ObservationGainRestorer(config(source.CARRIED_NOISELESS_RUN, "carried_noiseless")["model"]).eval()
    model.stage.prior.bias.fill_(.16)
    angle = np.linspace(-.5, .6, length)
    main = np.linspace(.72, 1.23, length) * np.exp(1j * angle)
    image = .1 * np.exp(-1j * angle)
    propagation = eye(length, format="csr", dtype=np.complex128)
    action = ReplayAction(propagation, main, image)
    full = oracle_batch([action])
    static_phase, static_gain = stage_action_components.main_controls(full)
    left, right = static_phase.actions[0], static_gain.actions[0]
    np.testing.assert_allclose(np.abs(left.main), np.abs(main))
    np.testing.assert_allclose(np.angle(left.main), angle[length // 2])
    np.testing.assert_allclose(np.angle(right.main), angle)
    np.testing.assert_allclose(np.abs(right.main), np.sqrt(np.mean(np.abs(main)**2)))
    for item in (left, right):
        assert item.propagation is propagation
        np.testing.assert_array_equal(item.image, image)

    reference = .023 * torch.randn(1, length, dtype=torch.complex64)
    noiseless = full.apply(reference)
    received = noiseless + .006 * torch.randn_like(noiseless)
    no_image = oracle_batch([ReplayAction(propagation, main, np.zeros_like(image))])
    waves, stats = stage_action_components.readouts(
        model, received, noiseless, (full, full, no_image, static_phase, static_gain))
    mapped = dict(zip(stage_action_components.MODES, waves, strict=True))
    args = dict(known_noise=(received - noiseless, torch.zeros_like(received)))
    old = model._restore(received, known_solve_action=(None, full), **args)
    torch.testing.assert_close(mapped["exact_second"], old.restored, rtol=0., atol=0.)
    assert not torch.equal(mapped["exact_second"], mapped["second_without_image"])
    assert max(stats["first_state_delta_max"]) == 0.
    assert max(stats["second_measurement_error_ratio"]) < 1e-6
