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


def test_packet_rounding_never_removes_a_feasible_binary_vector():
    import itertools
    from fractions import Fraction
    from tools.osr_scene_bound import integer_terms
    d = np.array([0, 9, 21, 24, 38, 38, 50, 50, 65])
    _, weights, den = integer_terms([('cell', 10, d)])
    for x in itertools.product((0, 1), repeat=len(d)):
        if sum(Fraction(10*v, int(k)) for k, v in zip(d, x) if k)<=1:
            assert np.max((weights/np.maximum(den,1))@x)<=1+1e-12


def test_three_disjoint_conflicts_need_three_whole_errors():
    from tools.osr_scene_bound import certificate
    mask = np.eye(3,dtype=bool)
    terms = [('known',2,np.array([3,3,3,0,0,0])), ('unknown',2,np.array([0,0,0,3,3,3]))]
    old, total, _ = certificate(mask, terms)
    assert old<=total
    flow, total, _ = certificate(mask, terms, integer=True)
    assert flow>total
