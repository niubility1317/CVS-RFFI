import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer, normal_equation_noise_error
from experiments.pamf_lora_main.observation_gain_clean_source import (
    LOCAL_STRUCTURE_RUN, NORMAL_EQUATION_RUN, TRIALS, original, read, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import fit, objective


def test_noise_loss_matches_the_adjoint_and_stops_direct_operator_gradient():
    torch.set_num_threads(2)
    recipe = recipe_for(read(original.RECIPE), TRIALS[LOCAL_STRUCTURE_RUN]['local025'])
    model = ObservationGainRestorer(recipe['model'])
    for size in (256, 8192):
        raw = torch.randn(2, size, dtype=torch.complex64)
        timing = model.timing(raw)
        action = model.receive_action(raw, raw, timing, raw)
        noise = .1 * torch.randn_like(raw)
        prediction = (.6 * noise).requires_grad_()
        precision = torch.rand_like(raw.real).add(1.).requires_grad_()
        loss = normal_equation_noise_error(prediction, noise, action, precision)
        torch.testing.assert_close(loss, torch.tensor(.16), atol=1e-6, rtol=1e-5)
        loss.backward()
        assert prediction.grad.isfinite().all() and prediction.grad.abs().sum() > 0
        assert precision.grad is None and all(p.grad is None for p in model.parameters())


def test_proposed_training_uses_both_stages_and_preserves_inference():
    cfg = read(original.RECIPE)
    base = recipe_for(cfg, TRIALS[LOCAL_STRUCTURE_RUN]['local025'])
    candidate = recipe_for(cfg, TRIALS[NORMAL_EQUATION_RUN]['adjoint025'])
    assert candidate['model'] == base['model'] and candidate['optimizer'] == base['optimizer']
    assert {k: v for k, v in candidate['loss'].items() if k != 'normal_equation_noise'} == base['loss']
    model = ObservationGainRestorer(candidate['model'])
    clean = torch.randn(2, 256, dtype=torch.complex64)
    noise = .1 * torch.randn(2, 2, 256, dtype=torch.complex64)
    data = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise,
                noise=noise, causal=torch.tensor([False, True]))
    raw = data['observed'].flatten(0, 1)
    with torch.no_grad():
        old, _ = objective(model, data, base['loss'])
        new, errors = objective(model, data, candidate['loss'])
        path = model._restore(raw, noise_supervision=noise.flatten(0, 1))
        torch.testing.assert_close(model(raw), path.restored, atol=0., rtol=0.)
        torch.testing.assert_close(errors['normal_equation_noise'], path.normal_equation_noise_error)
        torch.testing.assert_close(new - old, .25 * path.normal_equation_noise_error, atol=1e-5, rtol=1e-5)


def test_streamed_training_step_with_noise_supervision_on_both_native_lengths():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    recipe = recipe_for(read(original.RECIPE), TRIALS[NORMAL_EQUATION_RUN]['adjoint100'])
    recipe['optimizer'].update(steps=1, effective_batch=2)
    for size in (256, 8192):
        clean = torch.randn(4, size, dtype=torch.complex64)
        noise = .1 * torch.randn(4, 2, size, dtype=torch.complex64)
        data = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise,
                    noise=noise, causal=torch.tensor([False, True, False, True]))
        _, evidence = fit('observation', recipe, data, 1, 1, 17)
        assert evidence['steps'] == 1 and evidence['stream_source']
