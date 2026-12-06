from importlib import import_module
from pathlib import Path
import sys

import torch

repo = Path.cwd()
archive = Path(__file__).resolve().parent.parent / '20261126-phase1-lora-w24-final-radius-s2026112991-r01' / 'archive-parity'
sys.path[:0] = [str(archive), str(repo)]
from experiments import pamf_lora_main
pamf_lora_main.__path__.append(str(repo / 'experiments' / 'pamf_lora_main'))
from experiments.pamf_lora_main.w24_band_adapter import load_parent, restorer

training = import_module('experiments.pamf_lora_main.dura_w24_train')
torch.set_num_threads(1)
torch.manual_seed(294)
parent = training.DuraW24().eval()
fields = torch.randn(2, 8, 384, dtype=torch.complex64)
edges = torch.randn(2, 8, 48, dtype=torch.complex64)
rms = .4 + torch.rand(2, 8, 1)
quality = torch.rand_like(rms)
truth = torch.randn_like(fields)
with torch.no_grad():
    expected = parent.propose(fields, quality, rms, edges)[0]
for frequency in (False, True):
    torch.manual_seed(177)
    fitted = restorer(training, frequency=frequency)
    load_parent(fitted, parent.state_dict())
    assert fitted.band_adapter.training
    assert not fitted.priors[0].training
    stages = fitted.propose(fields, quality, rms, edges)[0]
    for actual, prior in zip(stages, expected, strict=True):
        torch.testing.assert_close(actual, prior, atol=0, rtol=0)
    (stages[-1] - truth).abs().square().mean().backward()
    assert all(parameter.grad is None for name, parameter in fitted.named_parameters()
               if not name.startswith('band_adapter.'))
    assert fitted.band_adapter.filter[-1].weight.grad.norm() > 0
    print('MODEL_SOURCE_PARITY_AND_ADAPTER_GRADIENT', frequency,
          sum(p.numel() for p in fitted.parameters()),
          sum(p.numel() for p in fitted.band_adapter.parameters()))
