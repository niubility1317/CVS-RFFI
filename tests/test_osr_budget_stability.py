import numpy as np
import pytest
from experiments.osr.budget_stability import measure,ARMS,STAGES


def test_one_missing_block_equals_exhaustive_post_arrival_omissions():
    rng=np.random.default_rng(802)
    history=[rng.normal(size=(5,n,4)) for n in STAGES]
    p=np.arange(5)
    z,table=measure(history,p,p[::-1],STAGES)
    for i in range(5):
        for c in range(26):
            exact=min(np.delete(x[i,c],j).mean() for x in history if x.shape[1]>c for j in range(4))
            assert np.isclose(exact,table[i,c])
    assert np.allclose(z[:,0],table.max(1))
    assert np.allclose(z[:,0],z[:,ARMS.index('anchor_lr')])
    assert np.allclose(z[:,ARMS.index('single_name')],table[p,p])
    assert np.allclose(z[:1],measure([x[:1] for x in history],p[:1],p[::-1][:1],STAGES)[0])
    with pytest.raises(ValueError):
        measure(history,p,p,[6,11,16,26])
