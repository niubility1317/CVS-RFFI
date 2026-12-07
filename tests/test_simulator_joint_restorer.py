import numpy as np
import pytest
from scipy.sparse import csr_matrix, eye
import torch

from experiments.pamf_lora_main.physical_inverse import ReplayAction
from experiments.pamf_lora_main.simulator_joint_restorer import (
    SimulatorAction, SimulatorJointRestorer, SimulatorObservation,
)


def test_simulator_action_matches_replay_and_its_real_adjoint():
    rng = np.random.default_rng(24)
    matrices = [
        csr_matrix([[1., .2j, 0.], [0., .9, .1], [0., -.3j, .8]]),
        csr_matrix([[.8, .1, .1j], [.2j, .9, 0.], [.1, 0., 1.]]),
    ]
    draws = rng.normal(size=(4, 2, 3)) + 1j * rng.normal(size=(4, 2, 3))
    source, target, main, image = draws.astype(np.complex64)
    actions = [ReplayAction(matrix, m, .1 * i) for matrix, m, i in zip(matrices, main, image, strict=True)]
    action = SimulatorAction.pack(actions, "cpu")
    x = torch.as_tensor(source).requires_grad_()
    y = torch.as_tensor(target).requires_grad_()
    projected = action.apply(x)
    transposed = action.adjoint(y)
    expect_projection = np.stack([a(w) for a, w in zip(actions, source, strict=True)])
    expect_transpose = np.stack([a.adjoint_iq(w) for a, w in zip(actions, target, strict=True)])
    torch.testing.assert_close(projected, torch.as_tensor(expect_projection, dtype=x.dtype))
    torch.testing.assert_close(transposed, torch.as_tensor(expect_transpose, dtype=x.dtype))
    forward_gradient, = torch.autograd.grad((projected.conj() * y).real.sum(), x)
    adjoint_gradient, = torch.autograd.grad((transposed.conj() * x).real.sum(), y)
    torch.testing.assert_close(forward_gradient, transposed.detach())
    torch.testing.assert_close(adjoint_gradient, projected.detach())


@pytest.mark.parametrize("length", [256, 8192])
def test_native_lengths_and_exact_clean_identity_with_trained_heads(length):
    torch.manual_seed(17)
    x = torch.randn(1, length, dtype=torch.complex64)
    action = SimulatorAction.pack([ReplayAction(eye(length, format="csr"), np.ones(length), np.zeros(length))], x.device)
    model = SimulatorJointRestorer()
    with torch.no_grad():
        for head in (model.disturbance.net[-1], model.prior.net[-1], model.real_gain.net[-1]):
            head.weight.uniform_(-.1, .1)
            head.bias.fill_(.2)
        result = model.estimate(x, SimulatorObservation(action, torch.zeros(1, 1)))
    torch.testing.assert_close(result.initial, x, atol=1e-7, rtol=2e-7)
    torch.testing.assert_close(result.waveform, x, atol=1e-7, rtol=2e-7)
    assert all(torch.count_nonzero(stage.disturbance) == 0 for stage in result.stages)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device unavailable"))])
def test_real_gain_changes_the_later_innovation_and_receives_gradient(device):
    length = 256
    torch.manual_seed(3)
    source = torch.randn(2, length, device=device, dtype=torch.complex64)
    physical = ReplayAction(eye(length, format="csr"), np.full(length, .7 + .1j), np.full(length, .04j))
    action = SimulatorAction.pack([physical, physical], device)
    model = SimulatorJointRestorer().to(device)
    observation = action.apply(source) + .2 * torch.randn_like(source)
    metadata = SimulatorObservation(action, torch.full((2, 1), .04, device=device))
    with torch.no_grad():
        model.disturbance.net[-1].bias[:] = torch.tensor([.3, -.2], device=device)
        model.real_gain.net[-1].bias.fill_(.5)
    learned = model.estimate(observation, metadata)
    disabled = model.estimate(observation, metadata, gain=False)
    torch.testing.assert_close(learned.stages[0].innovation, disabled.stages[0].innovation)
    assert (learned.stages[0].gain_edit.abs().mean() > 1e-3).item()
    assert (disabled.stages[0].gain_edit.abs().sum() == 0).item()
    for state in (learned, disabled):
        torch.testing.assert_close(state.stages[1].innovation, observation - action.apply(state.stages[0].waveform))
    assert (learned.stages[1].innovation - disabled.stages[1].innovation).abs().mean() > 1e-3
    assert (learned.waveform - disabled.waveform).abs().mean() > 1e-3
    (learned.waveform - source).abs().square().mean().backward()
    for head in (model.disturbance.net[-1], model.prior.net[-1], model.real_gain.net[-1]):
        assert head.bias.grad.isfinite().all()
        assert head.bias.grad.abs().sum() > 1e-7


@torch.no_grad()
def test_first_stage_terms_ablation_preserves_physical_equation_and_recomputes_state():
    from experiments.pamf_lora_main import simulator_joint_terms as terms

    torch.manual_seed(162)
    length = 256
    source = torch.randn(2, length, dtype=torch.complex64)
    physical = ReplayAction(eye(length, format="csr"), np.full(length, .75 + .3j), np.full(length, .09j))
    action = SimulatorAction.pack([physical, physical], "cpu")
    model = SimulatorJointRestorer()
    observed = action.apply(source) + .16 * torch.randn_like(source)
    metadata = SimulatorObservation(action, torch.full((2, 1), .04))
    model.disturbance.net[-1].bias.fill_(.25)
    model.prior.net[-1].bias.fill_(-.3)
    model.real_gain.net[-1].bias.fill_(.4)
    baseline = model.estimate(observed, metadata)
    start = model.physical_start(observed, metadata)
    results = {
        name: model.restore_from_start(start, use_prior=prior, use_disturbance=correction)
        for name, (prior, correction) in terms.CONDITIONS.items()
    }
    torch.testing.assert_close(results["joint"].waveform, baseline.waveform, atol=0, rtol=0)
    for result in results.values():
        torch.testing.assert_close(result.initial, baseline.initial, atol=0, rtol=0)
        torch.testing.assert_close(result.stages[1].innovation, observed - action.apply(result.stages[0].waveform))
    torch.testing.assert_close(results["measurement_only"].waveform, baseline.initial, atol=1e-6, rtol=1e-6)
    for name, (use_prior, use_disturbance) in terms.CONDITIONS.items():
        for stage in results[name].stages:
            assert bool(stage.prior.abs().sum() > 0.) == use_prior
            assert bool(stage.disturbance.abs().sum() > 0.) == use_disturbance
            assert bool(stage.gain_edit.abs().sum() > 0.) == use_disturbance
    assert any(not torch.allclose(results[key].stages[0].waveform, baseline.stages[0].waveform)
               for key in ("prior_only", "disturbance_only"))


def test_simulator_term_interaction_is_a_signed_same_packet_difference():
    from experiments.pamf_lora_main import simulator_joint_terms as terms

    columns = [[1, 0, 1], [0, 1, 1], [0, 1, 1], [1, 0, 1]]
    hits = {f"{name}_first": np.asarray(col, dtype=bool)
            for name, col in zip(terms.CONDITIONS, columns, strict=True)}
    np.testing.assert_array_equal(terms.interaction(hits, "first"), np.array([2, -2, 0]))


@torch.no_grad()
def test_first_stage_reference_changes_the_noise_direction_without_changing_dose_or_initial_state():
    from experiments.pamf_lora_main.simulator_disturbance_counterfactual import at_rms

    torch.manual_seed(165)
    length = 256
    source = torch.randn(2, length, dtype=torch.complex64)
    physical = ReplayAction(eye(length, format="csr"), np.full(length, .78 + .22j), np.full(length, .05j))
    action = SimulatorAction.pack([physical, physical], "cpu")
    model = SimulatorJointRestorer()
    model.disturbance.net[-1].bias.fill_(.28)
    model.prior.net[-1].bias.fill_(-.14)
    model.real_gain.net[-1].bias.fill_(.36)
    exact = .2 * torch.randn_like(source)
    received = action.apply(source) + exact
    start = model.physical_start(received, SimulatorObservation(action, torch.full((2, 1), .04)))
    baseline = model.restore_from_start(start)
    pred = baseline.stages[0].disturbance
    true_direction, valid = at_rms(exact, pred, start.scale)
    magnitude = lambda x: torch.linalg.vector_norm(x, dim=-1)
    torch.testing.assert_close(magnitude(true_direction), magnitude(pred))
    assert valid.all()
    assert not torch.allclose(true_direction, pred)
    replaced = model.restore_from_start(start, first_stage_disturbance=true_direction)
    torch.testing.assert_close(replaced.initial, baseline.initial, atol=0, rtol=0)
    torch.testing.assert_close(replaced.stages[0].disturbance, true_direction)
    assert not torch.allclose(replaced.stages[0].waveform, baseline.stages[0].waveform)
    torch.testing.assert_close(replaced.stages[1].innovation, received - action.apply(replaced.stages[0].waveform))
    assert replaced.stages[1].gain_edit.abs().mean() > 0.

    zero = torch.zeros_like(exact)
    unmatched, valid = at_rms(zero, pred, start.scale)
    assert not valid.any()
    torch.testing.assert_close(unmatched, zero)
    with pytest.raises(ValueError, match="one native waveform"):
        model.restore_from_start(start, first_stage_disturbance=exact[..., :64])


def test_source_only_disturbance_has_no_implication_for_clean_metadata_inputs():
    from experiments.pamf_lora_main.observation_gain_residual_oracle import simulator_metadata_batch

    real = np.tile(np.arange(256, dtype=np.float32), (2, 1))
    clean = real + 1j * real
    native, _, _ = simulator_metadata_batch(clean, clean, "clean", (None,) * len(clean), "cpu")
    exact, meta, errors = simulator_metadata_batch(
        clean, clean, "clean", (None,) * len(clean), "cpu", include_disturbance=True)
    assert native is None
    assert exact.shape == (2, 256) and exact.dtype == torch.complex64
    torch.testing.assert_close(exact, torch.zeros_like(exact))
    assert meta.expected_noise_power.count_nonzero().item() == 0 and errors == [0., 0.]
