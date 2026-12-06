from importlib import import_module
from pathlib import Path
import sys

import torch

repo = Path.cwd()
archive = Path(__file__).resolve().parent.parent / '20261126-phase1-lora-w24-final-radius-s2026112991-r01' / 'archive-parity'
sys.path[:0] = [str(archive), str(repo)]
from experiments import pamf_lora_main
pamf_lora_main.__path__.append(str(repo / 'experiments' / 'pamf_lora_main'))
from experiments.pamf_lora_main.w24_band_adapter import load_parent
from experiments.pamf_lora_main.w24_band_precision import restorer

training = import_module('experiments.pamf_lora_main.dura_w24_train')
torch.set_num_threads(1)
torch.manual_seed(974)
parent = training.DuraW24().eval()
observed = torch.randn(2, 8, 384, dtype=torch.complex64)
edges = torch.randn(2, 8, 48, dtype=torch.complex64)
rms = .4 + torch.rand(2, 8, 1)
quality = torch.rand_like(rms)
truth = torch.randn_like(observed)
with torch.no_grad():
    expected = parent.propose(observed, quality, rms, edges)[0]
for resolved in (False, True):
    torch.manual_seed(229)
    fitted = restorer(training, resolved=resolved)
    load_parent(fitted, parent.state_dict(), new_module='band_precision')
    assert fitted.band_precision.training and not fitted.priors[0].training
    stages = fitted.propose(observed, quality, rms, edges)[0]
    for actual, original in zip(stages, expected, strict=True):
        torch.testing.assert_close(actual, original, atol=0, rtol=0)
    (stages[-1] - truth).abs().square().mean().backward()
    assert all(p.grad is None for name, p in fitted.named_parameters() if not name.startswith('band_precision.'))
    assert fitted.band_precision.net[-1].weight.grad.norm() > 0
    print('ARCHIVE_IDENTITY_PRECISION', resolved, sum(p.numel() for p in fitted.parameters()),
          sum(p.numel() for p in fitted.band_precision.parameters()))
