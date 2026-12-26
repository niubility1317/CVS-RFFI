import numpy as np
import pytest
from experiments.pamf_phase2_practical.milkr import scalr_transfer as t
from tests.test_scalr_shared import sample


def test_causal_transfer_and_heldout_identity(tmp_path):
    x,p,y,ids = sample()
    names = tuple(f'name{i}' for i in range(11))
    for train, test in t.physical_folds(y,ids):
        assert set(ids[train]).isdisjoint(ids[test])
        np.testing.assert_array_equal(np.bincount(y[test]),np.ones(11))
    w = t.signal_preserving(x,y,'joint0')
    shifted = x.copy()
    shifted[(y<6)&(y%2==0)] *= 10
    np.testing.assert_allclose(w,t.signal_preserving(shifted,y,'joint0'))
    b = t.Transfer.register(names[:6],x[:30],p[:30],y[:30],ids[:30],'S1Q1','b')
    args = [names,x[30:],p[30:],y[30:],ids[30:],'S1Q1','c',b]
    c = t.Transfer.register(*args)
    c.save(tmp_path/'c.npz')
    loaded = t.Transfer.load(tmp_path/'c.npz')
    v = t.infer([b,c],x[:3],p[:3])[0]
    z = t.infer([b,loaded],x[:1],p[:1])[0]
    for key in t.VARIANTS:
        np.testing.assert_allclose(v[key][0], z[key][0], atol=1e-8)
    with pytest.raises(ValueError):
        t.infer([loaded],x[:1],p[:1])
    with pytest.raises(ValueError):
        t.Transfer.register(*args[:4],ids[:25],*args[5:])
    with pytest.raises(ValueError):
        t.Transfer.register(*args[:5],'S0Q0','c',b)
    with pytest.raises(ValueError):
        t.Transfer.register(names[::-1],*args[1:])
