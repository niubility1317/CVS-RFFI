from itertools import product

import numpy as np

from tools.osr_scene_bound import budgets, certificate


def test_unequal_tx_counts_and_hit_loss_share_all_known_denominator():
    y = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 3])
    scenes = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 1])
    hit = np.array([True, False, True, False, True, False, False, False, False, False])
    terms = list(budgets(y, 2, scenes, {'dura':hit}))
    np.testing.assert_array_equal(terms[5][2], [4, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    rates = np.stack([a*(d > 0)/np.maximum(d, 1) for _, a, d in terms])
    rng = np.random.default_rng(41)
    for mask in (np.zeros((5, 5), bool), rng.uniform(size=(5, 5)) < .3, np.eye(5, dtype=bool)):
        f, b, _ = certificate(mask, terms)
        best = min((rates @ np.r_[left, mask[~left].any(0)]).max()
                   for left in map(np.array, product((False, True), repeat=5)))
        assert f/b <= best+1e-10
        assert (f > b) == bool(mask.any())
