import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ReceiveAction
from experiments.pamf_lora_main.shared_iq_restorer import TimedReceiveAction


class ScaleAction:
    def __init__(self, scale):
        self.scale = scale

    def apply(self, value):
        return self.scale * value

    def adjoint(self, value):
        return self.scale.conjugate() * value


@pytest.mark.parametrize("length", [256, 8192])
def test_clean_interventions_replace_one_component_and_preserve_the_adjoint(length):
    from experiments.pamf_lora_main import clean_operator_components as probe

    torch.manual_seed(177)
    x, y = (torch.randn(2, length, dtype=torch.complex64) for _ in range(2))
    amplitude = torch.tensor([[.8], [1.1]])
    normalizer = torch.tensor([[1.2], [.9]])
    phase = torch.polar(torch.ones_like(x.real), torch.linspace(-.2, .5, length).expand_as(x.real))
    fir, timing = 1.2 + .15j, .9 - .10j
    channel = ReceiveAction(ScaleAction(fir), phase * amplitude / normalizer,
                            receive_amplitude=amplitude, response_normalizer=normalizer)
    action = TimedReceiveAction(channel, ScaleAction(timing))
    want = {
        "unit_amplitude": timing * phase / normalizer * fir,
        "unit_phase": timing * amplitude / normalizer * fir,
        "identity_fir": timing * phase * amplitude / normalizer,
        "identity_timing": phase * amplitude / normalizer * fir,
        "identity_solve": torch.ones_like(x),
    }
    variants = probe.components(action)
    assert tuple(variants) == tuple(want)
    for name, variant in variants.items():
        actual = variant.apply(x)
        torch.testing.assert_close(actual, x * want[name])
        torch.testing.assert_close((actual.conj() * y).mean(-1),
                                   (x.conj() * variant.adjoint(y)).mean(-1))
