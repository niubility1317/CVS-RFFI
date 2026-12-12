import numpy as np
import pytest
from experiments.pamf_phase2_practical.milkr import scalr_oneshot as m
from experiments.pamf_phase2_practical import scalr_complement_pilot as pilot
from tests.test_scalr_incremental import data, take


def test_class_removal_matches_explicit_smaller_system():
    rng = np.random.default_rng(123)
    z = rng.normal(size=(11, 7))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    K = z@z.T + .01*np.eye(11)
    A, k = K[:-1, :-1], K[-1:, :-1]
    Q, r, offset = m.dual(np.linalg.cholesky(A))
    h, e, c = m.influences(k, .01, Q, r, offset)
    v = K[-1, -1] - (k @ h.T)[0, 0] - (k @ r)[0] + offset
    for i in range(10):
        keep = np.arange(10)!=i
        B = np.block([[A[keep][:,keep],np.ones((9,1))],[np.ones((1,9)),np.zeros((1,1))]])
        q = np.r_[k[0,keep],1.]
        actual = K[-1,-1] - q @ np.linalg.solve(B,q)
        assert np.isclose(actual, v + h[0,i]**2/Q[i,i])
        assert np.isclose(c[0,i],e[0,i]*np.sqrt(v/actual))


def test_class_order_and_query_independence():
    f,y,ids,rule = data(1)
    def part(i):
        return take(f,i),f['z_id'][i],f['teacher_probs'][i],y[i],ids[i],rule
    b=m.fit(*part(slice(6)))
    a=m.fit(*part(slice(6,None)),previous=b)
    rev=m.fit(*part([9,8,7,6]),previous=b)
    d=a.evaluate(f,None,f['teacher_probs'])
    single=rev.evaluate(take(f,[2]),None,f['teacher_probs'][2:3])
    assert 0<=a.beta<=1 and set(d)==set(m.arms(1,4))
    for name in d:
        np.testing.assert_allclose(single[name][0],d[name][2],atol=1e-10)
    with pytest.raises(ValueError,match='one-shot'):
        m.fit(*part([0,1,2,3,4,5,5]))
    assert len(pilot.suite.expected(pilot.read(pilot.ONESHOT),'1-1'))==20
