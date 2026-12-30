import numpy as np
import pytest
from experiments.osr.budget_replicates import variance,measure,ARMS,STAGES


def test_variance_components_and_group_exchange():
    x=np.random.default_rng(25).normal(size=(3,6,4))
    w,b=variance(x)
    assert np.allclose((2*w+b)/3.,x.var(2,ddof=1)/4.)
    assert np.allclose(variance(x[:,:,[2,3,0,1]]),[w,b])
    assert np.allclose(variance(x[:,:,[1,0,3,2]]),[w,b])
    assert np.allclose(variance(np.ones_like(x)),0.)


def test_causal_registration_and_shifted_proposal():
    rng=np.random.default_rng(3)
    for i in (1,5):
        hist=[rng.normal(size=(4,n,4)) for n in STAGES[:i]]
        p=np.arange(4)
        a=p[::-1]
        s,v=measure(hist,p,a,STAGES[:i])
        assert np.array_equal(s[:,0],s[:,ARMS.index('anchor_lr')])
        assert np.allclose(s[:1],measure([q[:1] for q in hist],p[:1],a[:1],STAGES[:i])[0])
        assert np.allclose(s[:,ARMS.index('static')],hist[-1][p,p].mean(1))
        if i>1:
            _,before=measure(hist[:-1],p,a,STAGES[:i-1])
            assert np.all(v[:,:before.shape[1]]<=before+1.e-10)
            with pytest.raises(ValueError):
                measure(hist[:-1],p,a,STAGES[:i])
