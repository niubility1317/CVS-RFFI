from itertools import product

import numpy as np

from tools.osr_impostor_dependence import dependence


def test_exact_independent_and_joint_events():
    x = np.array([.4, .8, 1.3])
    u = np.array([[0., .2, .7], [1., .8, .1], [.3, .6, .9], [.9, 1.2, 0.]])
    result = dependence(x, u)
    separate = np.array(list(product(*u.T)))
    check = (x[:, None, None] <= u[None]).sum(2)
    np.testing.assert_allclose(result[2], (x[:, None] > separate.max(1)).mean())
    np.testing.assert_allclose(result[3], (check == 0).mean())
    np.testing.assert_allclose(result[-1], check[check > 0].mean())
    changed = u.copy()
    changed[:, 1:] = changed[::-1, 1:]
    alt = dependence(x, changed)
    np.testing.assert_allclose(result[:3], alt[:3])
    assert result[3] != alt[3]
