import numpy as np
import pytest
import torch

from experiments.pamf_lora_main.shared_receive_waveform import (
    GAIN_LIMITS, SharedReceiveWaveform, gain_projection, render_gain,
)
from experiments.pamf_lora_main.shared_receive_waveform_train import objective, training_view


@pytest.mark.parametrize("length", [256, 8192])
def test_native_iq_identity_and_real_adjoint(length):
    torch.manual_seed(15)
    net = SharedReceiveWaveform("refined")
    iq = torch.randn(1, length, dtype=torch.complex64)
    torch.testing.assert_close(net(iq), iq, atol=3e-6, rtol=3e-6)
    # Give the learned operator a nonzero mirror term and FIR tap before testing its adjoint.
    with torch.no_grad():
        net.estimator.core.out.bias[2:] += .2
        net.estimator.global_head.bias[5] += .3
    state = net.observation(iq)
    action = state.action
    rhs = torch.randn_like(iq)
    left = (action.apply(iq).conj() * rhs).real.mean()
    right = (iq.conj() * action.adjoint(rhs)).real.mean()
    torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-6)
    assert (state.precision > 0).all()


def test_band_update_satisfies_box_and_exact_per_band_optimum():
    torch.manual_seed(15)
    q = torch.randn(3, 256, dtype=torch.complex64)
    basis = torch.fft.fft(torch.randn_like(q), norm="ortho")
    reference_gain = torch.tensor([[-1., -.5, -.25, -.1, 0., .1, .25, 1.]]).expand(3, -1)
    signal = render_gain(q, basis, reference_gain)
    zero = torch.zeros_like(reference_gain)
    precision = torch.rand_like(q.real) + .1
    selected = gain_projection(basis, signal - q, zero, precision)
    torch.testing.assert_close(selected, reference_gain.clamp(*GAIN_LIMITS), atol=2e-6, rtol=2e-6)


def test_feedback_and_refinement_receive_training_gradients():
    torch.manual_seed(15)
    model = SharedReceiveWaveform("refined")
    ground = torch.randn(2, 256, dtype=torch.complex64)
    signal = ground + .3 * ground.roll(8, -1)
    noisy = signal + .25 * torch.randn_like(signal)
    total, costs = objective(model, noisy, signal, ground, joint=True)
    total.backward()
    assert torch.isfinite(total)
    assert costs["action"] > 0
    assert model.refinement[-1].weight.grad.abs().max() > 0
    assert model.direction.out.weight.grad.abs().max() > 0
    assert model.estimator.global_head.weight.grad.abs().max() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_four_training_view_permissions():
    wave = torch.tensor([[1.+0.j]])
    a = dict(clean=wave, reference=wave * 1j, signal=2 * wave, observed=torch.stack((3 * wave, 4 * wave), 1))
    b = dict(clean=wave, reference=wave * -1j, signal=5 * wave, observed=torch.stack((6 * wave, 7 * wave), 1))
    for scenario, expected in {
        "identity": [[1, 1, 1], [1, 1, 1]],
        "fixed_action_two_noises": [[3, 2, 1], [4, 2, 1]],
        "two_actions_no_noise": [[2, 2, 1], [5, 5, 1]],
        "full_practical": [[3, 2, 1], [7, 5, 1]],
    }.items():
        actual = [[x.real.item() for x in training_view(a, b, scenario, view)] for view in (0, 1)]
        np.testing.assert_array_equal(actual, expected)


def test_scorer_refuses_source_truth_before_predictions(tmp_path, monkeypatch):
    from experiments.pamf_lora_main import shared_receive_waveform_run as run

    state = tmp_path / "state.json"
    run.write(state, {"status": "RUNNING"})
    monkeypatch.setattr(run, "spec", lambda _: ({}, tmp_path, tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="both frozen"):
        run.score(None)


def test_formal_gate_checks_both_source_datasets(tmp_path, monkeypatch):
    from experiments.pamf_lora_main import shared_receive_waveform_formal as formal

    proof = {"status": "SOURCE_SCORED", "truth_last": True, "target_reads": 0,
             "advance": ["one_way"], "passes": {"lora": {"one_way": True}, "wisig": {"one_way": False}}}
    formal.write(tmp_path / "state.json", proof)
    rt = {"run_root": str(tmp_path)}
    monkeypatch.setattr(formal.source, "spec", lambda _: (rt, tmp_path, tmp_path))
    with pytest.raises(ValueError, match="both datasets"):
        formal.source_runtime(tmp_path, "one_way")
    proof["passes"]["wisig"]["one_way"] = True
    formal.write(tmp_path / "state.json", proof, exclusive=False)
    assert formal.source_runtime(tmp_path, "one_way") == rt
