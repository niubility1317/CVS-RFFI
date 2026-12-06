import numpy as np
import torch

from experiments.pamf_lora_main.observation_gain_timing_separability_probe import split_indices, fit_probe, evaluate


def test_stratified_split_is_disjoint_and_preserves_all_packets():
    rx = np.repeat([0, 1], 120)
    scenes = np.tile(np.repeat([0, 1, 2], 40), 2)
    causal = np.tile(np.arange(40) % 2 == 0, 6)
    train, held = split_indices(rx, scenes, causal, 7)
    assert len(np.intersect1d(train, held)) == 0
    assert sorted(np.concatenate([train, held])) == list(range(240))
    for r in [0, 1]:
        for s in [0, 1, 2]:
            for c in [False, True]:
                assert ((rx[held] == r) & (scenes[held] == s) & (causal[held] == c)).any()


def test_probe_can_detect_separable_source_features_without_holdout_leakage():
    torch.manual_seed(8)
    torch.set_num_threads(2)
    x = torch.randn(200, 12)
    y = (x[:, 0] > 0).float()
    train, held = torch.arange(150), torch.arange(150, 200)
    logits = fit_probe(x, y, train, held, False, 8)
    assert evaluate(logits, y[held])["balanced_accuracy"] > .9
