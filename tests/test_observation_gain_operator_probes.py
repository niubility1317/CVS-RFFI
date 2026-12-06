import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer, ReceiverContext
from experiments.pamf_lora_main.observation_gain_clean_source import (
    CONTEXT_SCALE_RUN, OPERATOR_PROBE_RUN, RECEIVER_CONTEXT_RUN, TRIALS, action_evidence, readouts, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_probe_training import PROBE_KEYS, build_probes, probe_packet
from experiments.pamf_lora_main.observation_gain_train import SCENES, simulate_packet, fit


ROOT = Path(__file__).parents[1]
RECIPE = json.loads((ROOT / "experiments/pamf_lora_main/observation_gain_recipe.json").read_text(encoding="utf-8"))


def test_probe_variants_have_identical_forward_and_equal_total_probe_weight():
    base = recipe_for(RECIPE, TRIALS[OPERATOR_PROBE_RUN]["forward_probe"])
    adjoint = recipe_for(RECIPE, TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"])
    assert base["loss"].pop("operator_probe_forward") == .75
    assert adjoint["loss"].pop("operator_probe_forward") + adjoint["loss"].pop("operator_probe_adjoint") == .75
    assert adjoint == base


@pytest.mark.parametrize("length,rf,causal", [(256, (25e6, 2462e6), True), (8192, (1e6, 868.1e6), False)])
def test_probes_replay_the_existing_pair_and_apply_the_exact_actions(length, rf, causal):
    rng = np.random.default_rng(105)
    raw = np.exp(1j * rng.normal(size=length).cumsum()).astype(np.complex64)
    args = raw, 23, 1, "practical_low_urban", causal
    policy = RECIPE["sampling"]
    expected = simulate_packet(*args, *rf, policy, oracle=True)
    actual = probe_packet(*args, rf, policy)
    for have, want in zip(actual[:4], expected[:4], strict=True):
        np.testing.assert_array_equal(have, want)
    probe, forward, adjoint = actual[-3:]
    for value in (probe, forward, adjoint):
        assert value.dtype == np.complex64 and value.shape == (length,)
    np.testing.assert_allclose(np.abs(probe), 1., atol=1e-7)
    np.testing.assert_allclose(forward, expected[-1](probe), atol=1e-7)
    np.testing.assert_allclose(adjoint, expected[-1].adjoint_iq(probe), atol=1e-7)


def test_cache_builder_requires_exact_frozen_pairs_before_writing(tmp_path):
    rx, ids = np.array([1]), np.array([13])
    packet = np.ones((1, 256), dtype=np.complex64)
    scene, causal = np.array([SCENES.index("practical_low_urban")]), np.array([True])
    rf = (25e6, 2462e6)
    policy = dict(RECIPE["sampling"], workers=1)
    old = simulate_packet(packet[0], 13, 1, "practical_low_urban", True, *rf, policy)
    cache = {k: torch.tensor(x[None]) for k, x in zip(("clean", "reference", "observed", "signal"), old[:4], strict=True)}
    good = tmp_path / "probes.pt"
    build_probes(packet, ids, rx, scene, causal, rf, policy, ROOT, cache, good)
    extra = torch.load(good, weights_only=True)
    assert set(extra) == set(PROBE_KEYS)
    cache["observed"][0, 0, 2] += 1.
    rejected = tmp_path / "rejected.pt"
    with pytest.raises(ValueError, match="frozen observed"):
        build_probes(packet, ids, rx, scene, causal, rf, policy, ROOT, cache, rejected)
    assert not rejected.exists()


def test_noise_cosine_is_signed_and_has_no_truth_label_argument():
    noise = torch.ones(2, 256, dtype=torch.complex64)
    result = SimpleNamespace(stages=(SimpleNamespace(noise=noise), SimpleNamespace(noise=-noise)),
                             phase_rotation=noise, receive_amplitude=None, response_normalizer=None, signal_prediction=None)
    summary = action_evidence(result, noise, noise)
    torch.testing.assert_close(summary["stage_1_noise_cosine"], torch.ones(2))
    torch.testing.assert_close(summary["stage_2_noise_cosine"], -torch.ones(2))


@pytest.mark.parametrize("length", [256, 8192])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_joint_probe_targets_train_both_native_shapes_without_a_reader(length):
    recipe = recipe_for(RECIPE, TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"])
    recipe["optimizer"].update(steps=1, effective_batch=2)
    clean, probe = (torch.randn(2, length, dtype=torch.complex64) for _ in range(2))
    noise = .05 * torch.randn(2, 2, length, dtype=torch.complex64)
    pairs = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None]+noise,
                 noise=noise, causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=.9*probe, probe_adjoint_target=.9*probe)
    model, proof = fit("observation", recipe, pairs, 1, 1, 17)
    assert isinstance(model, ObservationGainRestorer) and proof["steps"] == 1
    assert proof["stream_source"] and model(clean.cuda()).shape == clean.shape



@pytest.mark.parametrize("length", (256, 8192))
def test_receiver_context_separates_relative_phase_from_magnitude(length):
    torch.manual_seed(132)
    observed = torch.randn(2, length, dtype=torch.complex64)
    coarse = torch.randn_like(observed)
    phase = torch.polar(torch.ones(2, 1), torch.tensor([[.3], [1.2]]))
    for mode in ("magnitude", "coherent"):
        context = ReceiverContext(20, 8, mode)
        ref = context.band_features(observed, coarse, 8)
        torch.testing.assert_close(context.band_features(phase * observed, phase * coarse, 8), ref)
        phase_change = context.band_features(phase * observed, coarse, 8)
        if mode == "magnitude":
            torch.testing.assert_close(phase_change, ref)
        else:
            assert not torch.allclose(phase_change, ref)
        fir, rotation = context(observed, coarse)
        assert fir.shape == (2, 16) and rotation.shape == (2, 8)
        assert torch.count_nonzero(fir) == torch.count_nonzero(rotation) == 0


def test_context_reaches_receive_action_and_keeps_its_transpose_and_alternative_reads():
    torch.manual_seed(2132)
    base = recipe_for(RECIPE, TRIALS[CONTEXT_SCALE_RUN]["context_blind"])
    cfg = recipe_for(RECIPE, TRIALS[RECEIVER_CONTEXT_RUN]["receiver_coherent"])
    other = recipe_for(RECIPE, TRIALS[RECEIVER_CONTEXT_RUN]["receiver_magnitude"])
    assert cfg["loss"] == base["loss"] == other["loss"]
    assert cfg["model"] == {**other["model"], "receiver_context": "coherent"}
    control = ObservationGainRestorer(base["model"])
    model = ObservationGainRestorer(cfg["model"])
    raw = torch.randn(2, 256, dtype=torch.complex64)
    with torch.no_grad():
        for param in (model.fir.net[-1].weight, model.phase[-1].weight):
            param.uniform_(-.1, .1)
        model_weights = model.state_dict()
        control.load_state_dict({key: model_weights[key] for key in control.state_dict()})
        torch.testing.assert_close(model(raw), control(raw), rtol=0, atol=0)
        model.receiver_context.net[-1].bias.fill_(.26)
        active = model(raw)
        bypass = model._restore(raw, receiver_context_off=True).restored
        assert not torch.allclose(active, bypass)
        torch.testing.assert_close(bypass, control(raw), rtol=0, atol=0)
        timing = model.timing(raw)
        action = model.receive_action(raw, .8 * raw, timing, 1j * raw)
        sample, probe = torch.randn_like(raw), torch.randn_like(raw)
        v = (action.apply(sample).conj() * probe).real.sum(dim=-1)
        u = (sample.conj() * action.adjoint(probe)).real.sum(dim=-1)
        torch.testing.assert_close(v, u, atol=1e-5, rtol=1e-5)
    assert readouts(RECEIVER_CONTEXT_RUN)[-2:] == ("context_off", "receiver_context_off")
