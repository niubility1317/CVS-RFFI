import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import objective, relative_error
from test_observation_gain_joint_dose import config


def test_clean_joint_calibration_uses_identity_probes_and_the_delivered_second_measurement():
    torch.manual_seed(178)
    recipe = config(source.CLEAN_ACTION_DISTURBANCE_RUN, "clean_joint")
    model = gain.ObservationGainRestorer(recipe["model"])
    with torch.no_grad():
        model.phase[-1].bias[0] = .16
        model.stage.direction.bias.fill_(.13)
        model.stage.innovation_gain.net[-1].bias.fill_(.25)
    clean = torch.randn(2, 256, dtype=torch.complex64)
    probe = torch.randn_like(clean).requires_grad_()
    signal = (.91 + .18j) * clean
    noise = .25 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise,
                 noise=noise, causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.91 + .18j) * probe.detach(),
                 probe_adjoint_target=(.91 - .18j) * probe.detach())
    loss, terms = objective(model, batch, recipe["loss"])
    target = probe.detach()
    read = model._restore(clean, capture=True, action_probe=target, probe_adjoint=True,
                          reference=clean, joint_dose_reference=clean)
    scale = gain.power(target).clamp_min(1e-12)
    errors = [relative_error(read.probe_forward, target, scale),
              relative_error(read.probe_adjoint, target, scale)]
    stage = read.stages[1]
    total_removal = stage.observation_offset + stage.noise + stage.joint_dose * stage.innovation_edit
    wanted = .5 * (sum(errors) / 2 + gain.power(total_removal / gain.rms(clean)).mean())
    torch.testing.assert_close(terms["clean_joint_calibration"], wanted)
    assert torch.isfinite(loss)
    terms["clean_joint_calibration"].backward()
    assert model.phase[-1].bias.grad.norm() > 0.
    assert model.stage.direction.bias.grad.norm() > 0.
    assert model.stage.innovation_gain.net[-1].bias.grad.norm() > 0.
    assert probe.grad is None
    assert model(clean).shape == clean.shape
