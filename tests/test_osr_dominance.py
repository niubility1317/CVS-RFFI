"""Check integer error certificates against all accepted-known subsets on tiny graphs."""
from itertools import product

import numpy as np

from tools.osr_dominance import conflicts, certificates, flow_bound


def test_tied_observations_conflict_and_strictly_incomparable_pairs_do_not():
    x = np.array([[0., 1.], [1., 1.]])
    y = np.array([[0., 1.], [2., 0.]])
    np.testing.assert_array_equal(conflicts(x, y), [[True, False], [False, False]])


def test_integer_bounds_match_exhaustive_small_graphs():
    rng = np.random.default_rng(34)
    for k, u in [(2, 4), (6, 5), (8, 4)]:
        patterns = np.array(list(product((False, True), repeat=k)))
        for _ in range(10):
            edges = conflicts(rng.integers(0, 4, (k, 3)), rng.integers(0, 4, (u, 3)))
            hit = rng.integers(0, 2, k).astype(bool)
            forced = np.any(patterns[:, :, None] & edges, axis=1).sum(1)
            miss = (~patterns).sum(1)
            loss = (~patterns & hit).sum(1)
            assert certificates(edges, hit)[2] <= forced[(miss <= k//10) & (loss <= k//50)].min()
            for a, b, c in [(1, 2, 1), (0, 1, 4), (1, 0, 1)]:
                minimum = (a*miss + b*loss + c*forced).min()
                assert minimum == flow_bound(edges, hit, a, b, c)
