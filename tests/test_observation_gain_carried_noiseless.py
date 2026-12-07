import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_joint_dose import config


def test_carried_measurement_uses_both_actual_stage_edits_and_the_exact_source_target():
    torch.manual_seed(180)
    recipe = config(source.CARRIED_NOISELESS_RUN, "carried_noiseless")
    control = config(source.R168_STUDENT_RUN, "ridge015")
    assert recipe["model"] == control["model"]
    assert recipe["optimizer"] == control["optimizer"]
    assert recipe["loss"]["second_measurement"] == .375
    model = gain.ObservationGainRestorer(recipe["model"])
    with torch.no_grad():
        model.stage.direction.bias.fill_(.12)
        model.stage.innovation_gain.net[-1].bias.fill_(.25)
    clean = torch.randn(2, 256, dtype=torch.complex64)
    probe = torch.randn_like(clean)
    signal = (.93 + .14j) * clean
    noises = .22 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noises,
                 noise=noises, causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.93 + .14j) * probe, probe_adjoint_target=(.93 - .14j) * probe)
    _, terms = objective(model, batch, recipe["loss"])
    disturbed_iq = batch["observed"].flatten(0, 1)
    target = signal.repeat_interleave(2, dim=0)
    practical = model._restore(disturbed_iq).stages[1]
    identity = model._restore(clean).stages[1]

    def relative_error(stage, iq, truth):
        prediction = iq - stage.observation_offset - stage.noise - stage.joint_dose * stage.innovation_edit
        return gain.power((prediction - truth) / gain.rms(iq)).mean()

    expected = .5 * (relative_error(practical, disturbed_iq, target) + relative_error(identity, clean, clean))
    torch.testing.assert_close(terms["second_measurement"], expected)
    terms["second_measurement"].backward()
    assert model.stage.direction.bias.grad.norm() > 0.
    assert model.stage.innovation_gain.net[-1].bias.grad.norm() > 0.
