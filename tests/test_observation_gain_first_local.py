import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import local_spectral_error, objective
from test_observation_gain_joint_dose import config


@pytest.mark.parametrize("length", (256, 8192))
def test_complex_spectrum_balances_supported_weak_components_without_amplifying_empty_bins(length):
    t = torch.arange(length)
    tones = torch.exp(2j * torch.pi * t * torch.tensor([[3.], [13.], [27.]]) / 32)
    strong, weak, empty = tones.unbind(0)
    target = (3. * strong + .35 * weak)[None]
    assert local_spectral_error(target, target) == 0.
    strong_error = local_spectral_error(target + .1 * strong, target)
    weak_error = local_spectral_error(target + .1 * weak, target)
    empty_error = local_spectral_error(target + .1 * empty, target)
    assert weak_error > strong_error > empty_error >= 0.
    scale = .7 + .5j
    torch.testing.assert_close(local_spectral_error((target + .1 * weak) * scale, target * scale), weak_error)
    assert torch.isfinite(local_spectral_error(target, torch.zeros_like(target)))


def test_matched_training_arms_add_only_a_first_stage_loss():
    torch.manual_seed(161)
    base = config(source.JOINT_DOSE_RUN, "dose_source_calibrated")
    temporal = config(source.FIRST_LOCAL_RUN, "first_local_waveform")
    spectral = config(source.FIRST_LOCAL_RUN, "first_local_spectrum")
    assert temporal == {**base, "loss": {**base["loss"], "first_local_waveform": .5}}
    assert spectral == {**base, "loss": {**base["loss"], "first_local_spectrum": .5}}
    assert source.readouts(source.FIRST_LOCAL_RUN) == source.readouts(source.JOINT_DOSE_RUN)
    model = gain.ObservationGainRestorer(spectral["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.91 + .14j) * clean
    noise = .18 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.91 + .14j) * probe, probe_adjoint_target=(.91 - .14j) * probe)
    base_loss, base_terms = objective(model, batch, base["loss"])
    for recipe, term in ((temporal, "first_local_waveform"), (spectral, "first_local_spectrum")):
        augmented, terms = objective(model, batch, recipe["loss"])
        assert set(terms) == {*base_terms, term}
        torch.testing.assert_close(augmented - base_loss, .5 * terms[term], atol=1e-5, rtol=1e-4)
        gradients = torch.autograd.grad(terms[term], (model.stage.prior.weight,
                                                      model.stage.innovation_gain.net[-1].weight))
        assert all(gradient.isfinite().all() and gradient.norm() > 0. for gradient in gradients)
