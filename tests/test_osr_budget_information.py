import numpy as np
import pytest
from experiments.osr.budget_information import (consistency,scale_bank,information,posterior_scale,
                                                 combine,ARMS)


def test_uniform_evidence_is_neutral_and_common_shifts_cancel():
    x=np.random.default_rng(36).normal(size=(3,26))
    assert np.allclose(consistency(x,np.zeros_like(x)),0.)
    assert np.all(consistency(x,x)>0.)
    assert np.allclose(consistency(x,x),consistency(x+99,x-48))
    with pytest.raises(ValueError):
        consistency(x,x[:,:20])


def test_measured_uncertainty_binding_and_reference_shapes():
    rng=np.random.default_rng(715)
    x=rng.normal(size=(120,4))
    x[:,2:]=np.abs(x[:,2:])+.001
    model=(posterior_scale(rng.normal(size=(120,6)),np.arange(120)//20),scale_bank(x))
    t=rng.normal(size=(4,6,4))
    v=information(model,x,x[:4],t)
    assert np.allclose(information(model,x,x[:1],t[:1]),v[:1])
    assert np.isfinite(v).all() and v.shape==(4,3)
    p=np.arange(len(t))
    history,out=combine(None,np.stack((t,t),axis=3),np.zeros(4),np.column_stack((p,v)),p,p,p)
    assert out.shape==(4,len(ARMS))
    assert np.allclose(out[:,ARMS.index('field')],history[:,:,8].max(1))
