import numpy as np
import pytest
from scipy.sparse import diags, eye
import torch

from experiments.pamf_lora_main.physical_inverse import ReplayAction
from experiments.pamf_lora_main import observation_gain_residual_oracle as diagnostic
from experiments.pamf_lora_main import simulator_inversion as inverse
from experiments.pamf_lora_main.simulator_inversion_source import identity_evidence, train_gain


def test_signed_gains_are_equivalent_to_correcting_the_physical_observation():
    rng = np.random.default_rng(148)
    n = 17
    propagation = diags((.11 + .07j, 1., .15j), (-2, 0, 1), shape=(n, n), format="csr")
    action = ReplayAction(propagation, .8 * np.exp(.1j * np.arange(n)), np.full(n, .14j))
    wave = rng.normal(size=n) + 1j * rng.normal(size=n)
    matrix = inverse.real_receive_matrix(action).toarray()
    np.testing.assert_allclose(inverse.complex_iq(matrix @ inverse.stacked_iq(wave)), action(wave), atol=1e-12)
    np.testing.assert_allclose(inverse.complex_iq(matrix.T @ inverse.stacked_iq(wave)), action.adjoint_iq(wave), atol=1e-12)
    nominal = .06
    front, basis, _ = inverse.inverse_evidence(action, wave, nominal)
    gain = np.array([.4, -.3, .22, -.11])
    residual = wave - action(front)
    correction = np.fft.ifft((gain @ inverse.band_masks(n)) * np.fft.fft(residual))
    ridge = inverse.RIDGE_FLOOR + nominal / np.mean(np.abs(wave) ** 2)
    direct = np.linalg.solve(matrix.T @ matrix + ridge * np.eye(2*n), matrix.T @ inverse.stacked_iq(wave + correction))
    np.testing.assert_allclose(front + gain @ basis, inverse.complex_iq(direct), atol=3e-7, rtol=1e-6)


@pytest.mark.parametrize("n", (256, 8192))
def test_clean_identity_training_features_match_the_native_physical_path(n):
    torch.manual_seed(148)
    clean = torch.randn(2, n, dtype=torch.complex64)
    action = ReplayAction(eye(n), np.ones(n), np.zeros(n))
    analytic = identity_evidence(clean, torch.from_numpy(inverse.band_masks(n))[None])
    explicit = [inverse.inverse_evidence(action, row.numpy(), 0.) for row in clean]
    for tensor, values in zip(analytic, zip(*explicit, strict=True), strict=True):
        torch.testing.assert_close(tensor, torch.from_numpy(np.stack(values)), atol=3e-7, rtol=1e-5)


@pytest.mark.parametrize("mode", ("fixed", "conditional"))
def test_one_training_step_updates_real_gain_using_both_views(mode):
    n = 24
    torch.manual_seed(148)
    clean = torch.randn(20, n, dtype=torch.complex64)
    action = ReplayAction(eye(n), np.ones(n), np.zeros(n))
    simulated = torch.stack((clean + .1, clean + .1j), dim=1)
    rows = [tuple(np.stack(column) for column in zip(*[inverse.inverse_evidence(action, obs.numpy(), .01)
                                                       for obs in views], strict=True)) for views in simulated]
    data = {key: np.stack(values) for key, values in zip(("front", "delivered", "features"), zip(*rows, strict=True), strict=True)}
    model, result = train_gain(mode, clean, data, 148, device="cpu", steps=1)
    learned = model.coefficients(torch.from_numpy(data["features"][:, 0]))
    assert learned.abs().max() > 0. and learned.abs().max() <= inverse.GAIN_LIMIT
    assert result["physical_packets"] == 20


def test_simulator_inverse_run_requires_full_balanced_source_panel(tmp_path):
    runtime = dict(run_id=diagnostic.INVERSE_GAIN_RUN, code_commit="test")
    folder = tmp_path / "lora"
    folder.mkdir()
    proof = diagnostic.expected(runtime)
    diagnostic.write(folder / "prediction.json", proof)
    indices = np.arange(600)
    receivers = indices // 120
    modes = len(proof["modes"])
    cases = len(proof["cases"])
    np.testing.assert_array_equal(diagnostic.diagnostic_subset(runtime, receivers), indices)
    np.savez(folder / "predictions.npz", ids=indices, rx=receivers, day=indices, decisions=np.zeros((cases, modes, 600)))
    assert diagnostic.frozen(runtime, tmp_path, "lora")[-1].shape[-1] == 600
    np.savez(folder / "predictions.npz", ids=indices[:120], rx=receivers[:120], day=indices[:120],
             decisions=np.zeros((cases, modes, 120)))
    with pytest.raises(ValueError, match="Incomplete frozen"):
        diagnostic.frozen(runtime, tmp_path, "lora")
