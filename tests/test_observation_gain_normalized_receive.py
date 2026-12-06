import json
from math import atanh, log
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer, rms
from experiments.pamf_lora_main.observation_gain_clean_source import ACTION_SUPPORT_RUN, GAIN_NORMALIZATION_RUN, TRIALS, recipe_for
from experiments.pamf_lora_main.observation_gain_train import fit, receive_amplitude_loss
from experiments.pamf_lora_main.shared_iq_restorer import PacketTiming


def recipe(run, arm):
    p = Path(__file__).parents[1] / "experiments/pamf_lora_main/observation_gain_recipe.json"
    return recipe_for(json.loads(p.read_text(encoding="utf-8")), TRIALS[run][arm])


def test_normalized_and_supervised_share_the_same_forward_and_budget():
    base = recipe(ACTION_SUPPORT_RUN, "gain_delay")
    normalized = recipe(GAIN_NORMALIZATION_RUN, "normalized_gain")
    supervised = recipe(GAIN_NORMALIZATION_RUN, "supervised_gain")
    assert supervised["loss"].pop("receive_amplitude") == 1.
    assert supervised == normalized
    assert normalized["model"].pop("normalize_receive_response") is True
    assert normalized == base


@pytest.mark.parametrize("length", [256, 8192])
def test_packet_gain_controls_the_receive_response_without_changing_the_adjoint(length):
    cfg = recipe(GAIN_NORMALIZATION_RUN, "supervised_gain")["model"]
    model = ObservationGainRestorer(cfg)
    two = torch.tensor(2.)
    with torch.no_grad():
        model.receive_gain.bias.fill_(atanh(.5))
        model.fir.net[-1].bias[16] = -.4
        model.fir.net[-1].bias[32] = .6
    anchor = torch.randn(2, length, dtype=torch.complex64)
    v = torch.randn_like(anchor)
    gate = torch.tensor([[0.], [1.]])
    timing = PacketTiming(gate, gate, 24)
    action = model.receive_action(anchor, anchor, timing, torch.zeros_like(anchor))
    transformed = action.apply(anchor)
    assert action.channel.response_normalizer.shape == (2, 1)
    assert not torch.allclose(action.channel.response_normalizer, torch.ones(2, 1))
    torch.testing.assert_close(rms(transformed) / rms(anchor), two.expand(2, 1))
    torch.testing.assert_close((transformed.conj() * v).sum(), (anchor.conj() * action.adjoint(v)).sum(),
                               atol=3e-4, rtol=4e-5)


def test_amplitude_target_uses_noiseless_observation_and_detaches_shape():
    g = torch.tensor([[2.]], requires_grad=True)
    shape = torch.full((1, 8), 4., dtype=torch.complex64, requires_grad=True)
    clean_g = torch.tensor([[2.]], requires_grad=True)
    result = SimpleNamespace(receive_amplitude=g, signal_prediction=shape*g, response_normalizer=torch.ones_like(g))
    identity = SimpleNamespace(receive_amplitude=clean_g)
    signal = torch.full_like(shape, 4.)
    value = receive_amplitude_loss(result, identity, signal, 4.)
    torch.testing.assert_close(value, torch.tensor(2*log(2)**2))
    grad, clean_grad, shape_grad = torch.autograd.grad(value, (g, clean_g, shape), allow_unused=True)
    torch.testing.assert_close(grad, torch.full_like(grad, log(2)))
    torch.testing.assert_close(clean_grad, torch.full_like(clean_grad, log(2)))
    assert shape_grad is None


@pytest.mark.parametrize("length", [256, 8192])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_supervised_gain_runs_native_streamed_f_free_optimizer(length):
    spec = recipe(GAIN_NORMALIZATION_RUN, "supervised_gain")
    spec["optimizer"].update(steps=1, effective_batch=2)
    clean = torch.randn(2, length, dtype=torch.complex64)
    signal = clean * torch.tensor([[.6], [1.3]])
    noise = .05 * torch.randn(2, 2, length, dtype=torch.complex64)
    pairs = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise,
                 noise=noise, causal=torch.tensor([False, True]))
    model, evidence = fit("observation", spec, pairs, 1, 1, 17)
    assert evidence["steps"] == 1 and evidence["stream_source"]
    assert torch.isfinite(model.receive_gain.bias).all()
    assert model.receive_gain.bias.abs().item() > 0
