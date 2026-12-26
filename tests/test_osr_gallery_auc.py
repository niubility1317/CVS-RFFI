from itertools import combinations
import numpy as np
import pytest

from tools.osr_gallery_auc import decompose


def test_exact_decomposition_equals_exhaustive_subset_average():
    r = np.random.default_rng(39)
    for n in (2, 6, 9):
        a, b = r.normal(size=(2, 7, n))
        y = n//2
        for k, row in enumerate(decompose(a, b, y, range(1, n+1)), 1):
            ref = []
            for c in combinations([i for i in range(n) if i != y], k-1):
                gallery = [y, *c]
                x, v = a[:, gallery], b[:, gallery].max(1)
                good = (x.argmax(1) == 0)[:, None]
                win = x.max(1)[:, None] > v
                ref.append([win.mean(), (win & good).mean(), (win & ~good).mean(),
                            (x[:, :1] > v).mean()])
            np.testing.assert_allclose(row, np.mean(ref, 0), atol=1e-12)
    with pytest.raises(ValueError, match='Tied'):
        list(decompose(np.ones((1, 3)), np.zeros((2, 3)), 1, [2]))
