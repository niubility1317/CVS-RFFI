import numpy as np
import pytest
from experiments.osr.budget_propensity import offsets,measure,ARMS


def test_suppress_genuine_score_and_track_unusually_attractive_name():
    rng=np.random.default_rng(17)
    y=np.repeat(np.arange(8),20)
    z=rng.normal(size=(len(y),8))
    z[:,3]+=4
    a,d=offsets(z,y)
    z[np.arange(len(z)),y]=1.e6
    b,_=offsets(z,y)
    assert np.allclose(a,b) and a[:,0].argmax()==3 and a[3,0]>0
    with pytest.raises(ValueError):
        offsets(z,y[::-1])


def test_no_calibration_leakage_and_neutral_limit():
    rng=np.random.default_rng(3)
    x=rng.normal(size=(11,6,4))
    p=rng.integers(0,6,len(x))
    q=[np.zeros((6,8))]
    z,_=measure([x],q,(6,),p,p)
    assert z.shape==(len(x),len(ARMS))
    assert np.allclose(z[:,0],z[:,ARMS.index('unadjusted')])
    with pytest.raises(ValueError):
        measure([x],q*2,(6,),p,p)
