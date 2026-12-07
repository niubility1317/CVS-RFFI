import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_joint_dose import config


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_stage_two_uses_the_measurement_accepted_by_the_first_solve(length):
    torch.manual_seed(166)
    base = config(source.JOINT_DOSE_RUN, "dose_source_calibrated")["model"]
    original = gain.ObservationGainRestorer({**base, "second_stage_measurement": "original"}).eval()
    carried = gain.ObservationGainRestorer({**base, "second_stage_measurement": "carried"}).eval()
    original.coarse.net[-1].bias.fill_(.3)
    original.stage.prior.bias.fill_(.3)
    original.stage.direction.bias.fill_(.09)
    original.stage.innovation_gain.net[-1].bias.fill_(-.2)
    carried.load_state_dict(original.state_dict())
    raw = .03 * torch.randn(2, length, dtype=torch.complex64)

    for options in ({}, {"solve_gain_mode": "off"}, {"fixed_joint_dose": (.25, 1.)}):
        control = original._restore(raw, capture=True, **options)
        result = carried._restore(raw, capture=True, **options)
        first, second = result.stages
        for a, b in zip(first.trajectory, control.stages[0].trajectory, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        expected = first.noise
        if options.get("solve_gain_mode") != "off":
            assert first.innovation_edit.abs().max() > 0.
            expected = expected + first.joint_dose * first.innovation_edit
        assert control.stages[1].observation_offset is None
        assert first.observation_offset is None
        torch.testing.assert_close(second.observation_offset, expected, atol=1e-8, rtol=1e-5)
        change = control.stages[1].trajectory[0] - second.trajectory[0]
        torch.testing.assert_close(change, expected, atol=1e-8, rtol=1e-5)
        assert not torch.allclose(control.restored, result.restored)
        if not options:
            simulated_noise = .12j * raw
            metrics = source.action_evidence(result, raw, simulated_noise, solve_gain=True,
                                             actual_joint_measurement=True)
            before = simulated_noise - second.observation_offset - second.noise
            after = before - second.joint_dose * second.innovation_edit
            for point, remaining in (("before", before), ("after", after)):
                torch.testing.assert_close(metrics[f"stage_2_remaining_noise_{point}_ratio"],
                                           (gain.rms(remaining) / gain.rms(raw)).flatten())
        for read in (second, control.stages[1]):
            assert torch.all(gain.power(read.noise) <= gain.power(read.trajectory[0]) + 1e-10)


def test_carried_measurement_uses_the_same_paired_training_recipe():
    original = config(source.STAGE_MEASUREMENT_RUN, "second_original")
    carried = config(source.STAGE_MEASUREMENT_RUN, "second_carried")
    assert carried == {**original, "model": {**original["model"], "second_stage_measurement": "carried"}}
    with pytest.raises(ValueError, match="Second-stage measurement"):
        gain.ObservationGainRestorer({**carried["model"], "joint_dose_head": False})

    torch.manual_seed(166)
    model = gain.ObservationGainRestorer(carried["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.91 + .14j) * clean
    noise = .18 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.91 + .14j) * probe, probe_adjoint_target=(.91 - .14j) * probe)
    loss, terms = objective(model, batch, carried["loss"])
    assert all(term.isfinite() for term in terms.values())
    loss.backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    assert model.stage.innovation_gain.net[-1].bias.grad.abs().sum() > 0.
