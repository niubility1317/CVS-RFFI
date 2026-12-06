import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import (
    HARD_TIMING_RUN, WEIGHTED_TIMING_RUN, TRIALS, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective


def test_weighted_timing_changes_only_causal_observation_loss():
    torch.set_num_threads(2)
    config = json.loads((Path(__file__).parents[1] / 'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    base = recipe_for(config, TRIALS[HARD_TIMING_RUN]['hard05'])
    model = ObservationGainRestorer(base['model']).eval()
    torch.manual_seed(17)
    clean = torch.randn(2, 256, dtype=torch.complex64)
    noise = .05 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise,
                 noise=noise, causal=torch.tensor([False, True]))
    with torch.no_grad():
        _, original = objective(model, batch, base['loss'])
        logits = model._restore(batch['observed'].flatten(0, 1), reference=clean.repeat_interleave(2, 0)).timing_logit[:, 0]
        causal_loss = F.binary_cross_entropy_with_logits(logits[2:], torch.ones_like(logits[2:]), reduction='sum') / 4
        for arm, weight in [('positive2', 2.), ('positive4', 4.)]:
            cfg = recipe_for(config, TRIALS[WEIGHTED_TIMING_RUN][arm])
            assert cfg['model'] == base['model'] and cfg['optimizer'] == base['optimizer']
            assert {k:v for k,v in cfg['loss'].items() if k != 'timing_positive_weight'} == base['loss']
            assert cfg['loss']['timing_positive_weight'] == weight
            _, costs = objective(model, batch, cfg['loss'])
            torch.testing.assert_close(costs['timing'] - original['timing'], (weight - 1) * causal_loss)
            for key in costs.keys() - {'timing'}:
                torch.testing.assert_close(costs[key], original[key])
