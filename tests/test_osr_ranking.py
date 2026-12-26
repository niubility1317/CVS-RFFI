import numpy as np
import pytest

from experiments.osr import ranking as m


def test_reciprocal_templates_have_same_alternatives_and_no_self_negatives():
    rows = np.array([(i, j, k) for i in range(6) for j in range(6) if i != j for k in range(48)])
    ix = m.match_rows()
    np.testing.assert_array_equal(rows[ix], rows[:, [1, 0, 2]])
    assert (ix[ix] == np.arange(len(ix))).all()
    with pytest.raises(ValueError):
        m.arrange(np.empty((24*30*47, 2, 95)), True)


def test_gradient_including_intercept_versus_symmetric_difference():
    rng = np.random.default_rng(37)
    data = rng.normal(size=(500, 2, 13))
    w = rng.normal(size=14)
    _, grad = m.objective(w, data)
    for k, v in enumerate(np.eye(14)):
        h = 1e-5
        diff = (m.objective(w+h*v, data)[0]-m.objective(w-h*v, data)[0])/(2*h)
        assert abs(grad[k]-diff) < 1e-8
