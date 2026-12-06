from importlib import import_module
from pathlib import Path
import sys

import torch

repo = Path.cwd()
sys.path.insert(0, str(repo))
archive = Path(__file__).with_name('archive-parity')
sys.path.insert(0, str(archive))
from experiments import pamf_lora_main
pamf_lora_main.__path__.append(str(repo / 'experiments' / 'pamf_lora_main'))

from experiments.pamf_lora_main.w24_third_prior import restorer

torch.set_num_threads(1)
torch.manual_seed(2182)
old = import_module('experiments.pamf_lora_main.dura_capacity')
training = import_module('experiments.pamf_lora_main.dura_w24_train')
control = restorer(training, 'radius_control').eval()
candidate = restorer(training, 'radius_adaptive').eval()
candidate.load_state_dict(control.state_dict(), strict=True)
sample = torch.randn(3, 8, 384, dtype=torch.complex64)
sample[0] = 1 + sample[0] * .01
y = sample / sample.abs().square().mean(-1, keepdim=True).sqrt()
rms = torch.rand(3, 8, 1) + .2
edges = torch.randn(3, 8, 48, dtype=torch.complex64)
quality = torch.rand_like(rms)


def check():
    a, action_a, variance_a, noise_a, mismatch_a = control.propose(y, quality, rms, edges)
    b, action_b, variance_b, noise_b, mismatch_b = candidate.propose(y, quality, rms, edges)
    for x, z in zip((*a[:2], action_a(y), variance_a, noise_a, mismatch_a),
                    (*b[:2], action_b(y), variance_b, noise_b, mismatch_b), strict=True):
        torch.testing.assert_close(x, z, rtol=0, atol=0)
    return a, b


@torch.no_grad()
def main():
    a, b = check()
    print('ACTUAL_ARCHIVE_STAGE_PARITY', float((a[-1] - b[-1]).abs().max()))

    # A known uncapped solve isolates the final projection in both implementations.
    edit = .9j * ((torch.arange(384) % 2) * 2 - 1)
    original = old.map_two
    try:
        old.map_two = lambda _a, observed, *_args: observed + edit
        a, b = check()
    finally:
        old.map_two = original
    def relative(z):
        return ((z - y).mul(rms).abs().square().mean((1, 2)) / (
            y.mul(rms).abs().square().mean((1, 2)))).sqrt()

    torch.testing.assert_close(relative(a[-1]), torch.full((3,), .55))
    torch.testing.assert_close(relative(b[-1])[1:], torch.full((2,), .9))
    assert .55 < float(relative(b[-1])[0]) < .552
    print('FINAL_PROJECTION_ONLY', relative(a[-1]).tolist(), relative(b[-1]).tolist())


if __name__ == '__main__':
    main()
