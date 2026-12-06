from dataclasses import replace
from importlib import import_module
from pathlib import Path
import sys

import torch

repo = Path.cwd()
archive = Path(__file__).resolve().parent.parent / '20261126-phase1-lora-w24-final-radius-s2026112991-r01' / 'archive-parity'
sys.path[:0] = [str(archive), str(repo)]
from experiments import pamf_lora_main
pamf_lora_main.__path__.append(str(repo / 'experiments' / 'pamf_lora_main'))
from experiments.pamf_lora_main.w24_outer_objective_source import objective_for

torch.set_num_threads(1)
torch.manual_seed(227)
training = import_module('experiments.pamf_lora_main.dura_w24_train')
archived = import_module('experiments.pamf_lora_main.dura_w24_model')
weights = training.DuraW24().eval()
tracker = training.WideTracker()
raw = torch.randn(4, 8192, dtype=torch.complex64)
recipe = replace(training.RECIPE, steps=1800, coarse_first=False)


def evaluate(*, half_primary):
    rng = torch.Generator().manual_seed(701)
    return objective_for(archived, half_primary=half_primary)(weights, tracker, raw, rng,
                                                             with_identity=True, recipe=recipe, step=1800)


control, reported = evaluate(half_primary=False)
candidate, comparison = evaluate(half_primary=True)
torch.testing.assert_close(reported, comparison, atol=0, rtol=0)
loss_weight = .35 * recipe.loss_weights(1800)[1]
delta = loss_weight * (reported[3] - reported[2])
torch.testing.assert_close(candidate - control, delta, atol=2e-7, rtol=5e-6)
parameter = next(weights.priors[-1].parameters())
old_grad, = torch.autograd.grad(control, parameter, retain_graph=True)
new_grad, = torch.autograd.grad(candidate, parameter)
expected_delta, = torch.autograd.grad(delta, parameter)
torch.testing.assert_close(new_grad - old_grad, expected_delta, atol=3e-7, rtol=5e-5)
print('ARCHIVED_TERMINAL_LOSS_AND_GRADIENT_DELTA', float(delta.detach()))
