import json
from pathlib import Path

import pytest
import torch

from experiments.pamf_lora_main.observation_gain_clean_source import (
    LOCAL_STRUCTURE_RUN, OVERLAP_NOISE_RUN, TRIALS, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import local_waveform_error


def test_local_loss_handles_both_native_lengths_and_quiet_blocks():
    for length in (256, 8192):
        reference = torch.ones(2, length, dtype=torch.complex64)
        reference[:, :128] = 0
        output = reference.clone()
        output[:, :32] = .1
        output.requires_grad_()
        loss = local_waveform_error(output, reference)
        assert torch.isfinite(loss) and loss > 0
        loss.backward()
        assert torch.isfinite(output.grad).all() and output.grad.abs().sum() > 0
        torch.testing.assert_close(local_waveform_error(output.detach() * 3, reference * 3), loss.detach())
        torch.testing.assert_close(local_waveform_error(reference, reference), torch.tensor(0.))
    with pytest.raises(ValueError):
        local_waveform_error(torch.zeros(1, 257, dtype=torch.complex64), torch.zeros(1, 257, dtype=torch.complex64))


def test_versions_share_parent_structure_and_training_rule():
    cfg = json.loads((Path(__file__).parents[1] / 'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    base = recipe_for(cfg, TRIALS[OVERLAP_NOISE_RUN]['overlap100'])
    for arm, weight in [('local025', .25), ('local100', 1.)]:
        trial = recipe_for(cfg, TRIALS[LOCAL_STRUCTURE_RUN][arm])
        assert trial['model'] == base['model'] and trial['optimizer'] == base['optimizer']
        assert {k: v for k, v in trial['loss'].items() if k != 'local_waveform'} == base['loss']
        assert trial['loss']['local_waveform'] == weight


def test_local_objective_on_native_lengths():
    from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
    from experiments.pamf_lora_main.observation_gain_train import objective, restoration_target

    torch.set_num_threads(2)
    cfg = json.loads((Path(__file__).parents[1] / 'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    base = recipe_for(cfg, TRIALS[OVERLAP_NOISE_RUN]['overlap100'])
    trial = recipe_for(cfg, TRIALS[LOCAL_STRUCTURE_RUN]['local025'])
    model = ObservationGainRestorer(base['model']).eval()
    for length in (256, 8192):
        clean = torch.randn(2, length, dtype=torch.complex64)
        noise = .05 * torch.randn(2, 2, length, dtype=torch.complex64)
        causal = torch.tensor([False, True])
        batch = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise, noise=noise, causal=causal)
        with torch.no_grad():
            old, _ = objective(model, batch, base['loss'])
            new, costs = objective(model, batch, trial['loss'])
            output = model._restore(batch['observed'].flatten(0, 1))
            identity = model._restore(clean)
            target = restoration_target(clean.repeat_interleave(2, 0), causal.repeat_interleave(2), True)
            expected = local_waveform_error(output.restored, target) + local_waveform_error(identity.restored, clean)
        torch.testing.assert_close(costs['local_waveform'], expected)
        torch.testing.assert_close(new - old, .25 * expected, atol=1e-5, rtol=1e-5)


def test_local_loss_streamed_optimizer_step_if_cuda_available():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from experiments.pamf_lora_main.observation_gain_train import fit

    cfg = json.loads((Path(__file__).parents[1] / 'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    recipe = recipe_for(cfg, TRIALS[LOCAL_STRUCTURE_RUN]['local100'])
    recipe['optimizer'].update(steps=1, effective_batch=2)
    for length in (256, 8192):
        clean = torch.randn(4, length, dtype=torch.complex64)
        noise = .05 * torch.randn(4, 2, length, dtype=torch.complex64)
        batch = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise,
                     noise=noise, causal=torch.tensor([False, True, False, True]))
        _, evidence = fit('observation', recipe, batch, 1, 1, 17)
        assert evidence['stream_source'] and evidence['steps'] == 1
