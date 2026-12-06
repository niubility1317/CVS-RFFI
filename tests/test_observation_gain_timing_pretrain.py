import copy
import json
from pathlib import Path

import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import PRETRAIN_TIMING_RUN, TRIALS, recipe_for
from experiments.pamf_lora_main.observation_gain_train import fit, fold_timing_normalization, pretrain_timing


def test_fold_preserves_the_standardized_timing_head_output():
    torch.manual_seed(3)
    layer = torch.nn.Linear(12, 20)
    original = copy.deepcopy(layer)
    mean, std, features = torch.randn(12), torch.rand(12) + .01, torch.randn(17, 12)
    expected = original((features - mean) / std)
    fold_timing_normalization(layer, mean, std)
    torch.testing.assert_close(layer(features), expected, atol=2e-5, rtol=2e-5)


def test_source_pretraining_handles_both_native_lengths_and_rejects_one_group():
    torch.set_num_threads(2)
    cfg = json.loads((Path(__file__).parents[1] / 'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    for length in (256, 8192):
        model = ObservationGainRestorer(recipe_for(cfg, TRIALS[PRETRAIN_TIMING_RUN]['pretrain_joint'])['model'])
        clean = torch.randn(4, length, dtype=torch.complex64)
        data = {'clean':clean, 'observed':torch.stack((clean, clean), dim=1),
                'causal':torch.tensor([False, True, False, True])}
        result = pretrain_timing(model, data, torch.device('cpu'), 2)
        assert result['timing_pretrain_steps'] == 2 and result['timing_pretrain_feature_rows'] == 12
        assert result['timing_pretrain_feature_exposures'] == 24
        assert torch.isfinite(model(clean)).all()
        data['causal'] = torch.zeros(4, dtype=torch.bool)
        with pytest.raises(ValueError, match='both simulated groups'):
            pretrain_timing(model, data, torch.device('cpu'), 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU needed for the real streamed training path')
def test_both_pretraining_policies_run_one_streamed_update():
    torch.set_num_threads(2)
    cfg = json.loads((Path(__file__).parents[1] / 'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    clean = torch.randn(4, 256, dtype=torch.complex64)
    noise = .1 * torch.randn(4, 2, 256, dtype=torch.complex64)
    data = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise,
                noise=noise, causal=torch.tensor([False, True, False, True]))
    for name in ('pretrain_joint','pretrain_frozen'):
        recipe = recipe_for(cfg, TRIALS[PRETRAIN_TIMING_RUN][name])
        recipe['optimizer'].update(steps=1, effective_batch=2, timing_pretrain_steps=2)
        model, evidence = fit('observation', recipe, data, 1, 2, 17)
        assert evidence['timing_pretrain_steps'] == 2 and evidence['stream_source']
        assert all(p.requires_grad == (name == 'pretrain_joint') for p in model.timing.parameters())
