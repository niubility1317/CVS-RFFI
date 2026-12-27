"""Reconstruct r47 from Phase2 enrollment and frozen parameters without a query or training record."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from experiments.osr.axis_frozen import Frozen, Membership, SPACE


def verify(path, banks):
    frozen = Frozen(path)
    model = None
    rows = []
    for n in (6, 11, 16, 26):
        old = Membership.load(banks / f'state-{n}.npz')
        start = 0 if model is None else len(model.names)
        added = np.array(old.gate.x[start:], copy=True)
        model = frozen.register(old.names[start:], old.ids[5*start:], added, previous=model)
        assert model.names == old.names and model.ids == old.ids
        for key in ('x', 'counts', 'audit'):
            np.testing.assert_array_equal(getattr(model.gate, key), getattr(old.gate, key))
        np.testing.assert_array_equal(model.gate.params['table'], old.gate.params['table'])
        np.testing.assert_allclose(model.gate.cuts, old.gate.cuts, rtol=1e-10, atol=1e-10)
        finite = np.isfinite(old.gate.cuts)
        diff = np.max(np.abs(model.gate.cuts[finite] - old.gate.cuts[finite]))
        x = old.gate.x.reshape(-1, 55, 320)
        gate = old.gate
        def uncached(q):
            return gate.apply_scores(gate.predict(q, gate.x, gate.params))
        def cached(q):
            return model.scores(q, space=SPACE)
        a, h = uncached(x)
        b, k = cached(x)
        np.testing.assert_array_equal(a >= 0, b >= 0)
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(h, k, atol=1e-10, rtol=1e-10)
        assert model.gate.reference_means.shape == (n, 6, 47)
        times = [[], []]
        for i in range(24):
            q = x[i:i+1]
            out = {}
            for j in (i % 2, 1 - i % 2):
                t = perf_counter()
                out[j] = (uncached, cached)[j](q)
                times[j].append(1000 * (perf_counter() - t))
            for left, right in zip(out[0], out[1]):
                np.testing.assert_allclose(left, right, atol=1e-10, rtol=1e-10)
        rows.append(dict(classes=n, support=len(x), decisions=a.size, max_cut_error=float(diff),
                         cache_bytes=model.gate.reference_means.nbytes,
                         uncached_ms=float(np.median(times[0])), cached_ms=float(np.median(times[1]))))
        print(json.dumps(rows[-1]), flush=True)
    return rows


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('parameters', type=Path)
    parser.add_argument('banks', type=Path)
    args = parser.parse_args()
    verify(args.parameters, args.banks)
