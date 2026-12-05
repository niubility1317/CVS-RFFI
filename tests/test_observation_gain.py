
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main.observation_gain import (
    ARMS, ObservationGainRestorer, equal_edit, load_observation_restorer, rms,
)
from experiments.pamf_lora_main.observation_gain_train import objective, simulate_packet
from experiments.pamf_lora_main.shared_iq_restorer import channels, proximal


RECIPE = json.loads((Path("experiments/pamf_lora_main") / "observation_gain_recipe.json").read_text())


def test_native_identity_and_loaded_weights(tmp_path):
    torch.manual_seed(1)
    params = {}
    for arm in ARMS:
        model = ObservationGainRestorer(RECIPE["model"], arm).eval()
        params[arm] = sum(p.numel() for p in model.parameters())
        path = tmp_path / f"{arm}.pt"
        torch.save(dict(recipe=RECIPE, arm=arm, state_dict=model.state_dict()), path)
        loaded = load_observation_restorer(path)
        with torch.no_grad():
            for n in (31, 256, 8192):
                raw = torch.randn(2, n, dtype=torch.complex64)
                output = loaded(raw)
                torch.testing.assert_close(output, raw, atol=4e-6, rtol=4e-6)
                torch.testing.assert_close(loaded(channels(raw)), channels(output))
                torch.testing.assert_close(loaded(raw[:1]), output[:1], atol=4e-6, rtol=4e-6)
    assert params["prior"] == params["observation"]


def test_gain_changes_observation_rhs_and_fixed_dose():
    torch.manual_seed(2)
    cfg = RECIPE["model"]
    model = ObservationGainRestorer(cfg)
    raw, noise = torch.randn(2, 256, dtype=torch.complex64) * .15 + 1, torch.randn(2, 256, dtype=torch.complex64) * .1
    weight = cfg["solve_strength"]
    # At fresh initialization, A is identity and p_1=y, p_2=x_1.
    # Retained spectral precision is tested numerically with the same identity operator.
    model.config["precision"] = dict(bands=16, contrast=0.)
    with torch.no_grad():
        result = model._restore(raw, known_noise=noise, transport=True)
        expected = raw - noise * (1. - (1. / (1. + weight))**2)
        torch.testing.assert_close(result.restored, expected, atol=2e-6, rtol=2e-6)
        on = model._restore(raw, known_noise=noise, capture=True)
        bypass = model._restore(raw, known_noise=noise, capture=True, physics_off=True)
        torch.testing.assert_close(bypass.restored, raw, atol=2e-6, rtol=2e-6)
        first_on, first_off = on.stages[0].trajectory, bypass.stages[0].trajectory
        torch.testing.assert_close(first_on[0], first_off[0])
        torch.testing.assert_close(first_on[1], first_off[1])
        assert not torch.allclose(first_on[2], first_off[2])
        assert not torch.allclose(on.stages[1].trajectory[0], bypass.stages[1].trajectory[0])
        torch.testing.assert_close(model._restore(raw, gain_mode="off").restored, raw, atol=2e-6, rtol=2e-6)
        model.stage.direction.bias.fill_(.2)
        model.stage.gain[-1].weight.normal_()
        scale = rms(raw)
        y = raw / scale
        feature = model.stage.features(y, y, torch.zeros_like(y), y)
        direction, learned = model.stage.noise(feature, y, y, "learned")
        _, fixed = model.stage.noise(feature, y, y, "fixed_rms")
        torch.testing.assert_close(rms(learned), rms(fixed))
        torch.testing.assert_close(fixed[:, 1:] / direction[:, 1:], (fixed / direction)[:, :1].expand_as(fixed[:, 1:]))
        a, b = equal_edit(raw, raw + learned, raw + fixed * 2.)
        torch.testing.assert_close(rms(a - raw), rms(b - raw))


def test_bounded_fir_phase_and_timing_have_exact_adjoint():
    torch.manual_seed(3)
    model = ObservationGainRestorer(RECIPE["model"])
    a, b = torch.randn(2, 256, dtype=torch.complex64), torch.randn(2, 256, dtype=torch.complex64)
    for head in (model.phase[-1], model.fir.net[-1]):
        torch.nn.init.normal_(head.weight, std=.2)
    model.timing.net[-1].bias.data.fill_(2.)
    timing = model.timing(a)
    action = model.receive_action(timing.advance(a), a, timing, a)
    left = (action.apply(a).conj() * b).sum(-1)
    right = (a.conj() * action.adjoint(b)).sum(-1)
    torch.testing.assert_close(left, right, atol=7e-6, rtol=2e-6)
    solved = proximal(a, b, action, .7, 2)
    assert ((solved - a).abs().square() + .7 * (action.apply(solved) - b).abs().square()).sum() < (
        .7 * (action.apply(a) - b).abs().square()).sum()


def test_clean_trajectory_penalizes_both_priors_without_changing_inference():
    torch.manual_seed(58)
    clean = torch.randn(2, 256, dtype=torch.complex64)
    noise = torch.randn(2, 2, 256, dtype=torch.complex64) * .1
    batch = dict(clean=clean, reference=clean, signal=clean, noise=noise,
                 observed=clean[:, None] + noise, causal=torch.zeros(2, dtype=torch.bool))
    model = ObservationGainRestorer(RECIPE["model"])
    with torch.no_grad():
        model.stage.prior.bias.fill_(.2)
    total, base = objective(model, batch, RECIPE["loss"])
    added, terms = objective(model, batch, dict(RECIPE["loss"], clean_trajectory=16.))
    assert terms["clean_trajectory"] > 0
    for key in base:
        torch.testing.assert_close(terms[key], base[key])
    torch.testing.assert_close(added - total, 16. * terms["clean_trajectory"])
    torch.testing.assert_close(model(clean), model._restore(clean, capture=True).restored)


@pytest.mark.parametrize("arm", ["observation_variance", "observation_repeat"])
def test_parallel_observation_variants_get_supervised_gradients(arm):
    torch.manual_seed(56)
    clean = torch.randn(2, 256, dtype=torch.complex64)
    noise = torch.randn(2, 2, 256, dtype=torch.complex64) * .3
    batch = dict(clean=clean, reference=clean, signal=clean, noise=noise,
                 observed=clean[:, None] + noise, causal=torch.zeros(2, dtype=torch.bool))
    torch.manual_seed(57)
    model = ObservationGainRestorer(RECIPE["model"], arm)
    torch.manual_seed(57)
    base = ObservationGainRestorer(RECIPE["model"])
    for name, initial in base.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], initial)
    total, terms = objective(model, batch, RECIPE["loss"])
    total.backward()
    head = model.variance if arm == "observation_variance" else model.stage.repeat_gate
    assert head.weight.grad.isfinite().all() and bool(head.weight.grad.abs().sum() > 0)
    assert ("variance" in terms) == (arm == "observation_variance")


@pytest.mark.parametrize("size,rf,causal", [(256, (25e6, 2.462e9), True), (8192, (1e6, 868.1e6), False)])
def test_same_signal_noise_coordinate_and_f_free_objective(size, rf, causal):
    rng = np.random.default_rng(4)
    raw = (rng.standard_normal(size) + 1j * rng.standard_normal(size)).astype(np.complex64)
    clean, ref, observed, signal, noise, action = simulate_packet(
        raw, 400, 1, "practical_low_urban", causal, *rf, RECIPE["sampling"], oracle=True)
    np.testing.assert_allclose(signal + noise, observed, atol=3e-7, rtol=3e-7)
    assert not np.array_equal(noise[0], noise[1])
    assert abs(np.vdot(noise[0], noise[1])) < .25 * np.linalg.norm(noise[0]) * np.linalg.norm(noise[1])
    np.testing.assert_allclose(action(ref), signal, atol=2e-6, rtol=2e-5)
    np.testing.assert_allclose(np.vdot(action(ref), noise[0]).real, np.vdot(ref, action.adjoint_iq(noise[0])).real,
                               atol=2e-6, rtol=2e-5)
    batch = {key: torch.from_numpy(value[None, ...]) for key, value in
             dict(clean=clean, reference=ref, signal=signal, observed=observed, noise=noise).items()}
    batch["causal"] = torch.tensor([causal])
    model = ObservationGainRestorer(RECIPE["model"])
    loss, costs = objective(model, batch, RECIPE["loss"])
    assert {"reconstruction", "stage_pair", "clean_identity", "noise", "direction", "action_fidelity"} <= costs.keys()
    loss.backward()
    assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in model.parameters())


def test_scorer_gates_truth_access_until_full_source_predictions(tmp_path, monkeypatch):
    from experiments.pamf_lora_main import observation_gain_source as runner
    from experiments.pamf_lora_main import unified_inherited_v_truth as truth_side

    def forbidden(*_args):
        pytest.fail("The scorer attempted to read truth before both sides froze")

    monkeypatch.setattr(truth_side, "source_truth", forbidden)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(runner, "spec", lambda _: ({"code_commit": "test"}, tmp_path, tmp_path, RECIPE))
    (tmp_path / "state.json").write_text('{"status": "RUNNING"}', encoding="utf-8")
    with pytest.raises(ValueError, match="must follow full prediction freeze"):
        runner.score(tmp_path / "runtime.json")

    def missing_side(folder, *_args, **_kwargs):
        if folder.name == "wisig":
            raise ValueError("WiSig predictions not frozen")
        return None

    (tmp_path / "state.json").write_text('{"status": "PREDICTIONS_FROZEN"}', encoding="utf-8")
    monkeypatch.setattr(runner, "frozen_predictions", missing_side)
    with pytest.raises(ValueError, match="WiSig predictions not frozen"):
        runner.score(tmp_path / "runtime.json")


def test_pair_and_batch_conversion_with_disabled_numpy_bridge(monkeypatch, tmp_path):
    from concurrent.futures import Future
    from experiments.pamf_lora_main import observation_gain_train as training

    def unavailable(*_args, **_kwargs):
        raise TypeError("expected np.ndarray (got numpy.ndarray)")

    class Executor:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def submit(self, function, *args):
            result = Future()
            result.set_result(function(*args))
            return result

    monkeypatch.setattr(torch, "from_numpy", unavailable)
    monkeypatch.setattr(training, "ProcessPoolExecutor", Executor)
    raw = np.ones((2, 256), dtype=np.complex64)
    policy = RECIPE["sampling"]
    data = training.fit_pairs(raw, np.array([1, 2]), np.array([0, 1]), np.array([2, 5]), np.array([False, True]),
                             (25e6, 2.462e9), policy, tmp_path)
    assert data["observed"].shape == (2, 2, 256) and data["observed"].dtype == torch.complex64
    data["causal"] = torch.tensor([False, True])
    tiny = dict(RECIPE, optimizer=dict(RECIPE["optimizer"], steps=1, effective_batch=2))
    model, report = training.fit("observation", tiny, data, 2, 2, 17)
    assert report["noisy_exposures"] == 4 and torch.isfinite(model(data["clean"])).all()


def test_noise_direction_supervision_is_finite_and_rewards_alignment():
    from experiments.pamf_lora_main.observation_gain_train import objective
    import copy
    cfg = copy.deepcopy(RECIPE["model"])
    torch.manual_seed(55)
    raw = torch.randn(2, 256, dtype=torch.complex64)
    noise = torch.randn(2, 2, 256, dtype=torch.complex64) * .1
    data = dict(clean=raw, reference=raw, signal=raw, observed=raw[:, None] + noise,
                noise=noise, causal=torch.zeros(2, dtype=torch.bool))
    model = ObservationGainRestorer(cfg)
    total, costs = objective(model, data, dict(RECIPE["loss"], noise_direction=.1))
    assert torch.isfinite(total) and torch.isfinite(costs["noise_direction"])
    total.backward()
    assert model.stage.direction.weight.grad.isfinite().all()
    assert model.stage.direction.weight.grad.abs().sum() > 0
