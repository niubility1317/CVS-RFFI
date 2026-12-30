import numpy as np
import pytest
from experiments.osr.budget_supplement import measure
from experiments.osr.budget_supplement_build import config,join
from experiments.osr.budget_interface import STAGES
from experiments.pamf_phase2_practical.io import read


def test_same_twenty_plus_disjoint_supplement():
    cfg=read('configs/osr_budget_264.json')
    config(cfg)
    with pytest.raises(ValueError):
        config(dict(cfg,osr_shots=20))
    a=np.arange(80).reshape(40,2)
    b=a+200
    result=join(a,b).reshape(2,40,2)
    assert np.array_equal(result[:,:20].reshape(40,2),a)
    assert np.array_equal(result[:,20:].reshape(40,2),b)
    with pytest.raises(ValueError):
        join(a[:-1],b)


@pytest.mark.parametrize('width',[STAGES[:1],STAGES])
def test_prefix_identity_and_repeated_bank_limit(width):
    rng=np.random.default_rng(77)
    old=[rng.normal(size=(4,n,4)) for n in width]
    combined=[np.concatenate((x,x),axis=2) for x in old]
    p=np.arange(4)
    z,_=measure(combined,p,width)
    assert np.allclose(z[:,0],z[:,1])
    assert np.allclose(z[:,1],z[:,2])
    assert np.allclose(z[:1],measure([x[:1] for x in combined],p[:1],width)[0])
    assert np.allclose(z[:,-2],old[-1][p,p].mean(1))
