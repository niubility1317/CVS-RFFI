import numpy as np
import pytest
from experiments.osr.budget_stratified import order,mixture,ARMS,STAGES


def test_disjoint_same_device_and_date_preserving_serpentine_order():
    rng=np.random.default_rng(25)
    x=rng.random(520)
    for dual in (True,False):
        perm=order(x,0,dual).reshape(-1,4,5)
        assert np.array_equal(np.sort(perm.ravel()),np.arange(len(x)))
        assert np.all(perm//20==np.arange(26)[:,None,None])
        if dual:
            assert np.isin((perm%20<10).sum(2),[2,3]).all()
        assert np.array_equal(perm[16:]-320,order(x[320:],16,dual).reshape(10,4,5))
    with pytest.raises(ValueError):
        order(x[:-1],0,True)


@pytest.mark.parametrize('width',[STAGES[:1],STAGES])
def test_two_partitions_compare_the_same_identity(width):
    rng=np.random.default_rng(2)
    left=[rng.normal(size=(4,n,4)) for n in width]
    right=[rng.normal(size=(4,n,4)) for n in width]
    a=np.arange(4)
    results,claims=mixture(left,right,a,a[::-1],width)
    assert np.array_equal(results[:,0],claims.max(1))
    assert (results[:,0]<=results[:,ARMS.index('after_mean')]+1.e-10).all()
    assert np.allclose(results[:,0],mixture(right,left,a,a[::-1],width)[0][:,0])
    assert np.allclose(results[0],mixture([t[:1] for t in left],[t[:1] for t in right],
                       a[:1],a[-1:],width)[0][0])
