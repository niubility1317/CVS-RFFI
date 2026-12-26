import numpy as np
import pytest

from experiments.osr.cohort import Cohort,adjusted
from experiments.osr.fusion import Fusion


def test_excluded_neighbors_are_literal_even_with_ties():
    rng = np.random.default_rng(28)
    for n in [6,11,16,26]:
        h = rng.integers(-3,4,size=(35,n)).astype(float)
        shift = rng.normal(size=n)
        v = adjusted(h,shift)
        k = int(np.ceil(np.sqrt(n-1)))
        for j in range(n):
            rivals = np.sort(np.delete(h,j,axis=1),axis=1)[:,-k:].mean(1)
            np.testing.assert_allclose(v[3,:,j],h[:,j]-.5*(rivals+shift[j]))
        np.testing.assert_allclose(adjusted(h+5,shift+5)[3],v[3],atol=1e-10)


def test_no_query_neighbors_and_exact_historical_replay(tmp_path):
    rng = np.random.default_rng(31)
    table = dict(table=.003*rng.normal(size=(5,142)))
    x = rng.normal(size=(11,5,43,320)).astype('f')
    q = rng.normal(size=(17,43,320)).astype('f')
    prev = Cohort.register(x[:6],params=table)
    state = Cohort.register(x[6:],prev)
    base = Fusion.register(x[6:],Fusion.register(x[:6],params=table))
    s,h = state.scores(q)
    np.testing.assert_allclose(s[:,:2],base.scores(q)[0][:,[3,6]],atol=1e-9)
    np.testing.assert_allclose(prev.scores(q)[0],Cohort.register(x[:6],params=table).scores(q)[0])
    np.testing.assert_allclose(state.scores(q[8:9])[0][0],s[8],atol=1e-9)
    assert (s[:,1::2]<=s[:,::2]).all()
    state.save(tmp_path/'v.npz')
    saved = Cohort.load(tmp_path/'v.npz')
    assert saved.verify_one(q[0],1)['margin']==pytest.approx(s[0,-1])
    np.testing.assert_allclose(saved.verify_one(q[0],1)['evidence'],h[0,-11:])
    with pytest.raises(ValueError):
        Cohort.register(x[6:],prev,table)
    with pytest.raises(ValueError):
        Cohort.register(x[:6,:4],params=table)
    with pytest.raises(ValueError):
        saved.verify_one(q[0],11)
