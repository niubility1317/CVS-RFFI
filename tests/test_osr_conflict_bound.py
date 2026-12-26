"""Verify weighted conflict bounds with and without a slack acceptance constraint."""
from itertools import product
import numpy as np
from tools.osr_conflict_bound import certify


def test_certificate_vs_enumerating_accepted_endpoints():
    rng = np.random.default_rng(35)
    for k, u in ((6, 7), (11, 5)):
        allowed = np.array(list(product([False, True], repeat=k)))
        for _ in range(5):
            graph = rng.random((k, u)) < .15
            hit = rng.random(k) < .6
            _, _, _, _, lower, opt = certify(graph, hit)
            feasible = ((~allowed).sum(1) <= k//10) & (((~allowed) & hit).sum(1) <= k//50)
            count = np.any(allowed[feasible, :, None] & graph, axis=1).sum(1)
            assert 0 <= lower <= count.min()
            assert abs(lower - np.ceil(opt-1e-7)) <= 1


def test_error_allowances_use_all_known_for_denominator():
    k, u = 100, 18
    graph = np.eye(k, u, dtype=bool)
    hit = np.arange(k) < u
    assert certify(graph, hit)[4] == 16
    assert certify(graph, ~hit)[4] == 8
    assert certify(np.zeros_like(graph), hit)[4] == 0
