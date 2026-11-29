import pytest
import torch

from experiments.pamf_lora_main.shared_innovation_model import RealInnovation, SharedInnovationDura
from experiments.pamf_lora_main import shared_innovation_train as training
from experiments.pamf_lora_main import shared_distilled_train as previous


@pytest.mark.parametrize('length', [256, 8192])
def test_innovation_is_real_bounded_dc_free_and_rotation_equivariant(length):
    torch.manual_seed(7)
    model = RealInnovation()
    with torch.no_grad():
        model.gain[-1].bias.fill_(.7)
    observed = torch.randn(2, length, dtype=torch.complex64)
    estimate = torch.randn(2, length, dtype=torch.complex64)
    correction = model(observed, estimate)
    block = min(length, 1024)
    out = torch.fft.fft(correction.unflatten(-1, (-1, block)), norm='ortho')
    delta = torch.fft.fft((observed-estimate).unflatten(-1, (-1, block)), norm='ortho')
    ratio = out/(delta+1e-12)
    assert out[..., 0].abs().max() < 2e-5
    assert ratio[..., 1:].imag.abs().max() < 2e-4
    assert ratio[..., 1:].real.abs().max() <= .5001
    rotate = torch.polar(torch.tensor(1.), torch.tensor(.83))
    torch.testing.assert_close(model(rotate*observed, rotate*estimate), rotate*correction, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(model(observed, observed), torch.zeros_like(observed), atol=1e-6, rtol=0)


def test_initial_gain_is_identity_and_receives_gradient():
    torch.manual_seed(11)
    model = RealInnovation()
    observed = torch.randn(2, 256, dtype=torch.complex64)
    estimate = torch.randn(2, 256, dtype=torch.complex64)
    correction = model(observed, estimate)
    assert torch.count_nonzero(correction) == 0
    correction.real[:, 0].sum().backward()
    assert model.gain[-1].weight.grad.abs().sum() > 0


def test_training_scope_uses_innovation_model_and_restores_previous_settings():
    before = previous.RUN, previous.SEED, previous.STEPS, previous.ScratchRelaxedDuraRealGain, previous.base.BATCH
    with training.training_settings():
        assert previous.RUN == training.RUN and previous.SEED == training.SEED and previous.STEPS == 10000
        assert previous.ScratchRelaxedDuraRealGain is training.SharedInnovationDura
        assert previous.base.BATCH == {'lora': 2, 'wisig': 16}
    assert (previous.RUN, previous.SEED, previous.STEPS, previous.ScratchRelaxedDuraRealGain, previous.base.BATCH) == before


def test_complete_unrolled_model_returns_finite_packet():
    model = SharedInnovationDura().eval()
    with torch.no_grad():
        output = model(torch.randn(1, 256, dtype=torch.complex64))
    assert output.shape == (1, 256) and torch.isfinite(output).all()
