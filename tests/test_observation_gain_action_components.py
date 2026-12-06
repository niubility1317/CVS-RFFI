import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import observation_gain_action_components as run
from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer


def test_stationary_and_no_image_change_separate_parts_of_the_receiver(monkeypatch):
    raw = np.array([1 + 1j, .5 - 2j, 3 + 1j, 2j])
    kernels = np.array([[1.], [2.], [.5], [1.5]])
    main = np.exp(1j * np.arange(4))
    image = np.full(4, .1 + .2j)
    propagated = kernels[:, 0] * raw
    signal = main * propagated + image * propagated.conj()
    observed = signal + .25j
    trace = dict(operator_main=main, operator_image=image, pre_agc_signal=signal)
    meta = dict(agc_gain_db=0.)
    monkeypatch.setattr(run.exact, "full_kernels", lambda *_: kernels)

    def render():
        return observed, signal, raw, slice(0, len(raw)), 0, meta, trace

    known, canonical, (stationary, no_image, exact) = run.action_components(
        raw, observed, "practical_low_urban", render)
    np.testing.assert_array_equal(known, signal)
    np.testing.assert_array_equal(canonical, raw)
    np.testing.assert_allclose(exact(raw), signal, atol=1e-12)
    np.testing.assert_allclose(no_image(raw), main * propagated, atol=1e-12)
    np.testing.assert_allclose(stationary(raw), kernels.mean() * (main * raw + image * raw.conj()), atol=1e-12)
    for action in (stationary, no_image, exact):
        np.testing.assert_allclose(np.vdot(action(raw), observed).real,
                                   np.vdot(raw, action.adjoint_iq(observed)).real, atol=1e-12)
    # LoRa's canonical coordinate returned by the steering trace is complex128.
    known_iq, canonical_iq, _ = run.prepare_batch(raw[None, :], observed[None, :], "practical_low_urban",
                                                  [render], "cpu")
    assert known_iq.shape == canonical_iq.shape == (1, len(raw))
    torch.testing.assert_close(canonical_iq, torch.tensor(raw[None, :], dtype=torch.complex64))
    with pytest.raises(ValueError, match="reproduce"):
        run.action_components(raw, observed + 1, "practical_low_urban", render)


@pytest.mark.parametrize("length", (256, 8192))
def test_solver_readout_preserves_r105_forward_and_clean_components(length):
    cfg = run.read(run.exact.replay.protocol.original.RECIPE)
    trial = run.exact.replay.protocol.TRIALS[run.axes.PARENT][run.axes.ARM]
    model = ObservationGainRestorer(run.exact.replay.protocol.recipe_for(cfg, trial)["model"])
    iq = torch.randn(1, length, dtype=torch.complex64)
    with torch.no_grad():
        expected = model(iq)
        _, _, operators = run.action_components(iq.numpy()[0], iq.numpy()[0], "clean", None)
        batch = tuple(run.oracle_batch([action]) for action in operators)
        output, scores = run.solver_readouts(model, iq, iq, iq, batch)
    assert len(output) + 2 == len(run.MODES)
    torch.testing.assert_close(output[0], expected, atol=0, rtol=0)
    assert scores["forward_exact"] == [0.]
    for setting in run.axes.SOLVERS:
        assert scores[f"{setting}_stationary_post2"] == scores[f"{setting}_exact_post2"]
    assert (model.config["solve_strength"], model.config["cg_steps"]) == run.axes.SOLVERS["fixed"]
